"""Decide whether to repeat the validation at the start of a SePT run."""

import json
from pathlib import Path
from tempfile import mkdtemp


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
