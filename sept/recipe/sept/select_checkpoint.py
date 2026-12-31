"""Select the Table 1 checkpoint for Qwen, Llama, DeepSeek or Phi."""

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import fmean

ROUNDS = range(50, 901, 50)
BENCHMARKS = ("math500", "amc23", "aime", "aime25", "olympiadbench", "minerva")
# The trainer logs the largest sampling budget under val-core.
METRICS = {
    k: [f"val-{section}/{name}/reward/pass@{k}" for name in BENCHMARKS]
    for k, section in ((1, "aux"), (8, "aux"), (32, "core"))
}
KEYS = tuple(key for group in METRICS.values() for key in group)


def has_fsdp_weights(actor):
    """A saved actor needs a config and one nonempty model shard per rank."""
    if not (actor / "config.json").is_file():
        return False
    shards = set()
    for path in actor.glob("model_world_size_*_rank_*.pt"):
        match = re.fullmatch(r"model_world_size_(\d+)_rank_(\d+)\.pt", path.name)
        if match and path.is_file() and path.stat().st_size:
            shards.add(tuple(map(int, match.groups())))
    world = len(shards)
    return world > 0 and all((world, rank) in shards for rank in range(world))


def save_validation_metrics(directory, step, metrics):
    """Keep the trainer's benchmark scores alongside the generated responses."""
    if not directory or step not in ROUNDS:
        return
    if not all(key in metrics for key in KEYS):
        return  # Other validation sets or sampling budgets.
    path = Path(directory) / f"{step}.metrics.json"
    values = {key: float(metrics[key]) for key in KEYS}
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def select_checkpoint(run_dir):
    directory = run_dir / "rollout_eval_data"
    scores = {}
    for step in ROUNDS:
        path = directory / f"{step}.metrics.json"
        if not path.is_file():
            if (directory / f"{step}.jsonl").is_file():
                raise ValueError(f"Missing six-benchmark metrics for round {step} at {path}")
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if not all(0 <= metrics.get(key, -1) <= 1 for key in KEYS):
            raise ValueError(f"Incomplete or invalid Pass@k scores in {path}")
        scores[step] = [fmean(metrics[key] for key in group) for group in METRICS.values()]
    if not scores:
        raise ValueError(f"No six-benchmark evaluations with 32 draws in rounds 50 to 900 under {run_dir}")
    # Round order breaks ties in favor of the earliest maximum.
    best = max(scores, key=lambda step: fmean(scores[step]))
    return best, scores[best], max(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Training output directory containing rollout_eval_data/")
    run_dir = parser.parse_args().run_dir.resolve()
    try:
        best, scores, last = select_checkpoint(run_dir)
    except ValueError as error:
        parser.error(str(error))
    passes = "  ".join(f"Pass@{k} {score:.2%}" for k, score in zip(METRICS, scores))
    print(f"Best round {best} (last candidate {last})  {passes}  AVG {fmean(scores):.2%}", file=sys.stderr)
    actor = run_dir / f"global_step_{best}" / "actor"
    latest = run_dir / "latest_checkpointed_iteration.txt"
    if latest.is_file():
        saved = latest.read_text().strip()
        if not saved.isdecimal() or best > int(saved):
            parser.error(f"Round {best} has not finished saving. Resume the run before selecting weights.")
    if not has_fsdp_weights(actor):
        parser.error(f"Missing or incomplete FSDP weights at {actor}")
    print(actor)


if __name__ == "__main__":
    main()
