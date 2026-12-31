"""Gemma 4 text-only SePT with PyTorch FSDP2 and native Transformers sampling."""

import argparse
import json
import os
import runpy
from datetime import timedelta
from pathlib import Path
from statistics import mean

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .core_utils import MODEL_PROFILES, compute_global_token_mean_nll, compute_source_temperature, unbiased_pass_at_k
from .prompt_profiles import BOXED as INSTRUCTION
from .resume import data_digest
from .select_checkpoint import BENCHMARKS

# Load the standalone grader without importing the older verl training stack.
GRADER = Path(__file__).resolve().parents[2] / "verl/utils/reward_score/entropy_math/__init__.py"
compute_score = runpy.run_path(str(GRADER))["compute_score"]


def load_model(path, dtype):
    config = AutoConfig.from_pretrained(path)
    text = config.get_text_config()
    if text.model_type != "gemma4_text":
        raise ValueError("Expected a Gemma 4 checkpoint or a saved text-only actor")
    # Google stores text weights under model.language_model. Exported actors
    # already have the plain causal-LM names. Never instantiate a vision tower.
    mapping = {r"^model\.language_model\.": "model."} if config.model_type == "gemma4" else None
    model, info = AutoModelForCausalLM.from_pretrained(
        path, config=text, key_mapping=mapping, dtype=dtype, attn_implementation="sdpa", output_loading_info=True
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"Incomplete Gemma 4 text weights: {info}")
    return model


def questions(path, tokenizer, training=False):
    def encode(messages):
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)

    columns = ["prompt"] if training else ["prompt", "reward_model"]
    for row in pq.read_table(path, columns=columns).to_pylist():
        messages = row["prompt"]
        if len(encode(messages)) > 1024:
            continue
        user = messages[-1]
        content = user["content"]
        if INSTRUCTION not in content:
            user["content"] += ("" if content.endswith((" ", "\n")) else " ") + INSTRUCTION
        ids = encode(messages)
        if len(ids) > 1024:
            raise ValueError("Boxed prompt exceeds 1,024 tokens")
        yield ids if training else (ids, row["reward_model"]["ground_truth"])


@torch.no_grad()
def sample(model, tokenizer, prompts, temperature, limit, top_p=1.0, top_k=0):
    """Keep the first stop token for training and discard only subsequent padding."""
    model.eval()
    inputs = tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt").to(model.device)
    result = model.generate(
        **inputs, do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k,
        max_new_tokens=limit, synced_gpus=False, use_cache=True,
    )
    tokens = result[:, inputs.input_ids.shape[1]:].cpu()
    stop = torch.isin(tokens, torch.as_tensor(model.generation_config.eos_token_id))
    ends = (stop.cumsum(1) == 0).sum(1) + 1
    return [row[:end].tolist() for row, end in zip(tokens, ends, strict=True)]


def balanced_partitions(lengths, world):
    """Equal-size Karmarkar–Karp partitioning with verl's attention workload."""
    items = sorted((s * (24576 + s), (i,)) for i, s in enumerate(lengths))
    states = [items[k:k + world][::-1] for k in range(0, len(items), world)]

    def priority(groups):
        cost, ids = groups[0]
        return cost - groups[-1][0], cost, len(ids), ids

    while len(states) > 1:
        states.sort(key=priority)
        a, b = states.pop(), states.pop()
        merged = [(x + y, i + j) for (x, i), (y, j) in zip(a, reversed(b), strict=True)]
        states.append(sorted(merged, reverse=True))
    return [sorted(ids) for _, ids in states[0]]


def update(model, optimizer, batch):
    # Each rank handles one sequence per microbatch. The denominator includes
    # all 64 responses. FSDP averages gradients across ranks.
    count = torch.tensor(sum(len(y) for _, y in batch), device=model.device)
    dist.all_reduce(count)
    total_tokens = count.item()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for prompt, response in batch:
        ids = torch.tensor([prompt + response], device=model.device)
        n = len(response)
        logits = model(input_ids=ids[:, :-1], logits_to_keep=n, use_cache=False).logits
        nll = torch.nn.functional.cross_entropy(logits[0].float(), ids[0, -n:], reduction="sum")
        (dist.get_world_size() * compute_global_token_mean_nll(nll, total_tokens)).backward()
        del logits, nll
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


def evaluate(model, tokenizer, benchmarks, output, limit, final=False):
    rank = dist.get_rank()
    sampler = dict(temperature=1.0, top_p=0.95 if final else 1.0, top_k=64 if final else 0, limit=limit)
    metrics = {}
    # All ranks gather exactly once, including a rank with no local questions.
    if not final:
        for layer in [*model.model.layers, model]:
            layer.unshard()
    shard = output / f"responses-{rank}.jsonl"
    with shard.with_suffix(".partial").open("w") as log:
        for name, rows in benchmarks.items():
            counts = torch.zeros(len(rows), device=model.device, dtype=torch.long)
            for i in range(rank, len(rows), dist.get_world_size()):
                prompt, gold = rows[i]
                answers = sample(model, tokenizer, [prompt] * 32, **sampler)
                texts = tokenizer.batch_decode(answers, skip_special_tokens=True)
                scores = [int(compute_score(text, gold)) for text in texts]
                counts[i] = sum(scores)
                record = dict(benchmark=name, index=i, outputs=texts, lengths=list(map(len, answers)), scores=scores)
                log.write(json.dumps(record) + "\n")
            dist.all_reduce(counts)
            values = counts.tolist()
            metrics[name] = {f"pass@{k}": mean(unbiased_pass_at_k(32, c, k) for c in values) for k in (1, 8, 32)}
    shard.with_suffix(".partial").replace(shard)
    dist.barrier()
    avg = mean(mean(row.values()) for row in metrics.values())
    if rank == 0:
        record = dict(sampler=sampler, scores=metrics, avg=avg)
        (output / "metrics.tmp").write_text(json.dumps(record, indent=2) + "\n")
        (output / "metrics.tmp").replace(output / "metrics.json")
        print(output, record, flush=True)
    return avg


def checkpoint(model, tokenizer, optimizer, root, progress):
    options = StateDictOptions(full_state_dict=True, cpu_offload=True)
    state = get_model_state_dict(model, options=options)
    path = root / f"global_step_{progress['step']}" / "actor"
    if dist.get_rank() == 0:
        # A previous interrupted save can leave an unpublished actor directory.
        path.mkdir(parents=True, exist_ok=True)
        if model.config.tie_word_embeddings:
            state.pop("lm_head.weight")
        save_file(state, path / "model.safetensors", metadata={"format": "pt"})
        model.config.architectures = ["Gemma4ForCausalLM"]
        model.config.save_pretrained(path)
        model.generation_config.save_pretrained(path)
        tokenizer.save_pretrained(path)
    del state
    optimizer_state = get_optimizer_state_dict(model, optimizer, options=options)
    rng = [None] * dist.get_world_size()
    gpu_rng = torch.cuda.get_rng_state() if model.device.type == "cuda" else None
    dist.all_gather_object(rng, (torch.get_rng_state(), gpu_rng))
    if dist.get_rank() == 0:
        # Publish only complete states. Keep all actor exports and one optimizer.
        pending = root / "latest.tmp"
        torch.save(dict(progress, optimizer=optimizer_state, rng=rng), pending)
        check = torch.load(pending, weights_only=True, map_location="cpu", mmap=True)
        if check["step"] != progress["step"] or not check["optimizer"]["state"]:
            raise RuntimeError("Incomplete training checkpoint")
        pending.replace(root / "latest.pt")
    dist.barrier()


def train(args, model, tokenizer, benchmarks, device, dtype, resume):
    rank, world = dist.get_rank(), dist.get_world_size()
    if 64 % world:
        raise ValueError("The number of processes must divide the 64-response minibatch")
    profile = MODEL_PROFILES["Gemma4-E2B-IT" if model.config.hidden_size == 1536 else "Gemma4-E4B-IT"]
    start_tau = profile["tau_s_start"] if args.start_tau is None else args.start_tau
    prompts = list(questions(args.train_file, tokenizer, training=True))
    recipe = dict(
        model=args.model, seed=args.seed, start_tau=start_tau, schedule=profile, max_tokens=args.max_tokens,
        train=data_digest(args.train_file), world=world, device=device.type, interval=args.interval,
        evaluation={name: data_digest(args.data / "benchmarks" / f"{name}.parquet") for name in benchmarks},
    )
    if resume and resume["recipe"] != recipe:
        raise ValueError("Training or evaluation settings changed. Use a new RUN_ID or restore the settings.")
    if resume and args.steps < resume["step"]:
        raise ValueError(f"TOTAL_STEPS is below the saved round {resume['step']}. Use a new RUN_ID for a shorter run.")
    generator = torch.Generator().manual_seed(args.seed)
    # The original three epochs each drop their final incomplete batch.
    usable = len(prompts) // 128 * 128
    order = resume["order"] if resume else []
    if not resume:
        for _ in range(3):
            # The original multi-worker TorchData loader consumes a draw at each epoch start.
            torch.randperm(len(prompts), generator=generator)
            order.extend(torch.randperm(len(prompts), generator=generator).tolist()[:usable])
    if len(order) < 128 * args.steps:
        raise ValueError("Requested more than three epochs of complete 128-question batches")

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    mesh = init_device_mesh(device.type, (world,))
    policy = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32)
    # Keep parameters gathered across decoding iterations. Backward reshards them.
    for layer in [*model.model.layers, model]:
        fully_shard(layer, mesh=mesh, mp_policy=policy, reshard_after_forward=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-7, weight_decay=0.01)
    first, scores = 0, {}
    if resume:
        first, scores = resume["step"], resume["scores"]
        options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)
        state = resume.pop("optimizer")
        set_optimizer_state_dict(model, optimizer, state if rank == 0 else {}, options=options)
        del state
        cpu_rng, gpu_rng = resume.pop("rng")[rank]
        torch.set_rng_state(cpu_rng)
        if gpu_rng is not None:
            torch.cuda.set_rng_state(gpu_rng)
        del cpu_rng, gpu_rng
    for step in range(max(1, first), args.steps + 1):
        if step > first:
            tau = compute_source_temperature(step, start_tau, profile["tau_s_end"], profile["anneal_steps"])
            batch = [prompts[i] for i in order[(step - 1) * 128:step * 128]]
            local = sample(model, tokenizer, batch[rank::world], tau, args.max_tokens)
            shards = [None] * world
            dist.all_gather_object(shards, local)
            answers = [a for chunk in zip(*shards, strict=True) for a in chunk]
            lengths = [len(x) + len(y) for x, y in zip(batch, answers, strict=True)]
            indices = balanced_partitions(lengths, world)[rank]
            pairs = [(batch[i], answers[i]) for i in indices]
            optimizer.param_groups[0]["lr"] = 1e-7 * min(1.0, step / 10)
            for start in (0, 64 // world):
                update(model, optimizer, pairs[start:start + 64 // world])
            if rank == 0:
                print(f"Round {step}  tau_s={tau:.6f}", flush=True)
            if step % args.interval and step != args.steps:
                continue
            progress = dict(step=step, recipe=recipe, order=order, scores=scores)
            checkpoint(model, tokenizer, optimizer, args.output, progress)
        elif step < args.steps and step % args.interval:
            # An earlier off-schedule endpoint is no longer a selection candidate.
            continue
        path = args.output / f"global_step_{step}"
        if step == first and (path / "metrics.json").is_file():
            scores[step] = json.loads((path / "metrics.json").read_text())["avg"]
        else:
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.manual_seed(args.seed + rank)
                scores[step] = evaluate(model, tokenizer, benchmarks, path, args.max_tokens)
        if rank == 0:
            (args.output / "selected_step.txt").write_text(f"{max(scores, key=scores.get)}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "eval"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--interval", type=int, default=25)
    parser.add_argument("--start-tau", type=float)
    args = parser.parse_args()
    if min(args.steps, args.interval, args.max_tokens) < 1:
        parser.error("Steps, evaluation interval and token limit must be positive")
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=2))
    try:
        latest = args.output / "latest.pt"
        resume = None
        source = args.model
        if args.mode == "train" and latest.is_file():
            resume = torch.load(latest, weights_only=True, map_location="cpu", mmap=True)
            source = args.output / f"global_step_{resume['step']}" / "actor"
        if dist.get_rank() == 0:
            args.output.mkdir(parents=True, exist_ok=bool(resume))
            print(args, flush=True)
        dist.barrier()
        dtype = torch.bfloat16 if cuda else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left")
        model = load_model(source, torch.float32 if args.mode == "train" else dtype).to(device)
        torch.manual_seed(args.seed + dist.get_rank())
        benchmarks = {
            name: list(questions(args.data / "benchmarks" / f"{name}.parquet", tokenizer)) for name in BENCHMARKS
        }
        if args.mode == "train":
            train(args, model, tokenizer, benchmarks, device, dtype, resume)
        else:
            evaluate(model, tokenizer, benchmarks, args.output, args.max_tokens, final=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
