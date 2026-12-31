"""The optional integration test runs entirely on CPU with synthetic weights and prompts."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "sept/examples/sept_gemma4_dsr.sh"


@pytest.mark.parametrize("mode,limit", [("train", "3072"), ("eval", "6144")])
def test_gemma4_launch(mode, limit):
    env = dict(PATH=os.environ["PATH"], MODEL_PATH="google/gemma-4-E2B-it", DRY_RUN="1")
    args = shlex.split(subprocess.check_output(["bash", LAUNCHER, mode], env=env, text=True))
    assert args[args.index("recipe.sept.gemma4") + 1] == mode
    for option, expected in {"--data": "data", "--max-tokens": limit, "--seed": "42", "--interval": "25"}.items():
        assert args[args.index(option) + 1] == expected


@pytest.mark.skipif(os.getenv("TEST_GEMMA4") != "1", reason="Requires the separate Gemma 4 environment")
def test_gemma4_train_resume_eval(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.syspath_prepend(str(LAUNCHER.parents[1]))
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        Gemma4Config,
        Gemma4ForCausalLM,
        Gemma4TextConfig,
        PreTrainedTokenizerFast,
    )

    from recipe.sept.gemma4 import balanced_partitions

    # Reference equal-count verl partitions, including ties and rank order.
    lengths = [8, 8, 12, 3, 1, 18, 19, 16, 15, 22, 8, 14, 17, 4, 21, 7]
    assert balanced_partitions(lengths, 4) == [[2, 6, 11, 13], [0, 4, 9, 12], [1, 3, 7, 14], [5, 8, 10, 15]]
    source = tmp_path / "source"
    config = Gemma4TextConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, global_head_dim=8,
        layer_types=["sliding_attention", "full_attention"] * 2, num_kv_shared_layers=2,
        vocab_size_per_layer_input=32, hidden_size_per_layer_input=8, final_logit_softcapping=30.0,
    )
    Gemma4Config(text_config=config).save_pretrained(source)
    model = Gemma4ForCausalLM(config)
    weights = {"model.language_model." + k: v for k, v in model.model.state_dict().items()}
    weights["model.vision_tower.test"] = torch.zeros(1)
    save_file(weights, source / "model.safetensors")
    backend = Tokenizer(models.WordLevel({"pad": 0, "eos": 1, "bos": 2, "unk": 3}, unk_token="unk"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="pad", eos_token="eos", bos_token="bos", unk_token="unk",
        chat_template="{{ bos_token }} {{ messages[0]['content'] }}", model_input_names=["input_ids", "attention_mask"],
    )
    tokenizer.save_pretrained(source)

    for folder in ("deepscaler", "benchmarks"):
        (tmp_path / folder).mkdir()
    prompts = [[dict(role="user", content=str(i))] for i in range(256)]
    pq.write_table(pa.table({"prompt": prompts}), tmp_path / "deepscaler/train.parquet")
    for name in ("math500", "amc23", "aime", "aime25", "olympiadbench", "minerva"):
        n = 1 if name == "math500" else 3  # uneven work across ranks, including zero local prompts
        table = pa.table({"prompt": prompts[:n], "reward_model": [{"ground_truth": "1"}] * n})
        pq.write_table(table, tmp_path / "benchmarks" / f"{name}.parquet")

    def run(name, steps, path=source, mode="train"):
        env = dict(os.environ, PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}", HF_HUB_OFFLINE="1",
                   MODEL_PATH=str(path), OUTPUT_DIR=str(tmp_path), DATA_DIR=str(tmp_path), RUN_ID=name,
                   N_GPUS="2", TEST_FREQ="1", TOTAL_STEPS=str(steps), MAX_TOKENS="2", OMP_NUM_THREADS="1")
        subprocess.run(["bash", LAUNCHER, mode], env=env, check=True, timeout=240)
        return tmp_path / f"sept_gemma4_dsr-{name}"

    full = run("full", 2)
    generator = torch.Generator().manual_seed(42)
    permutations = [torch.randperm(256, generator=generator).tolist() for _ in range(6)]
    assert torch.load(full / "latest.pt", weights_only=True)["order"] == sum(permutations[1::2], [])
    resumed = run("resumed", 1)
    initial = resumed / "global_step_1/metrics.json"
    stamp = initial.stat().st_mtime_ns
    stale = resumed / "global_step_2/metrics.json"
    stale.parent.mkdir()
    stale.write_text('{"avg": -1}')
    run("resumed", 2)
    assert initial.stat().st_mtime_ns == stamp
    assert stale.read_bytes() == (full / "global_step_2/metrics.json").read_bytes()
    actor = Path("global_step_2/actor")
    assert (full / actor / "model.safetensors").read_bytes() == (resumed / actor / "model.safetensors").read_bytes()
    result = run("eval", 2, resumed / actor, "eval")
    sampler = json.loads((result / "metrics.json").read_text())["sampler"]
    assert sampler["top_p"] == 0.95 and sampler["top_k"] == 64
    rows = [json.loads(line) for f in result.glob("responses-*.jsonl") for line in f.read_text().splitlines()]
    assert len(rows) == 16 and all(len(row["scores"]) == 32 for row in rows)
