"""Keep the training recipe and completed evaluations consistent on resume."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp


def data_digest(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_run_recipe(config):
    """Allow longer runs and logging changes without mixing experiments under one RUN_ID."""
    trainer, data = config["trainer"], config["data"]
    if trainer.get("val_only") or trainer.get("resume_mode") != "auto":
        return
    policy = config["actor_rollout_ref"]
    recipe = {
        "model": policy["model"]["path"],
        "data": data,
        "actor": policy["actor"],
        "sampling": policy["rollout"],
        "scorer": config.get("custom_reward_function"),
    }
    for key in ("balance_batch", "freeze_generator", "enable_train_temperature", "nnodes", "n_gpus_per_node", "test_freq"):
        recipe[key] = trainer.get(key)
    for key in ("train_files", "val_files"):
        paths = data[key] if isinstance(data[key], list) else [data[key]]
        recipe[key] = [data_digest(p) if Path(p).is_file() else p for p in paths]
    path = Path(trainer["default_local_dir"]) / "recipe.json"
    if path.is_file():
        old = json.loads(path.read_text())
        changed = [k for k, value in recipe.items() if old.get(k) != value]
        if changed:
            raise ValueError(f"Changed {', '.join(changed)} since {path}. Use a new RUN_ID or restore the settings.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(recipe, indent=2) + "\n")
        pending.replace(path)


def validation_output_dir(directory, step):
    """Keep explicit re-evaluations separate from existing checkpoint scores."""
    if any((Path(directory) / f"{step}.{suffix}").exists() for suffix in ("jsonl", "metrics.json")):
        return mkdtemp(prefix="val_only-", dir=directory)
    return directory


def should_validate_on_start(trainer, step, expected_rows):
    if trainer.get("val_only", False):
        return True
    if not trainer.get("val_before_train", True):
        return False
    directory = trainer.get("validation_data_dir")
    if trainer.get("resume_mode", "auto") != "auto" or not directory:
        return True

    # A write can be interrupted even on the final row. Stream the JSONL so
    # a full 32-draw panel never needs to be held in memory during resume.
    count = 0
    try:
        with (Path(directory) / f"{step}.jsonl").open(encoding="utf-8") as stream:
            for count, line in enumerate(stream, 1):
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("step") != step:
                    return True
                if not {"input", "output", "score"} <= row.keys():
                    return True
    except (FileNotFoundError, ValueError):
        return True
    return count != expected_rows
