"""Exercise Table 1 selection using the trainer's six-benchmark metric names."""

import subprocess
import sys
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[1] / "sept/recipe/sept"
sys.path.insert(0, str(RECIPE))
try:
    from select_checkpoint import save_validation_metrics, select_checkpoint
finally:
    sys.path.pop(0)


def metrics(p1, p8, p32):
    values = {}
    for task in ("math500", "amc23", "aime", "aime25", "olympiadbench", "minerva"):
        values[f"val-aux/{task}/reward/pass@1"] = p1
        values[f"val-aux/{task}/reward/pass@8"] = p8
        values[f"val-core/{task}/reward/pass@32"] = p32
    return values


def test_select_checkpoint(tmp_path):
    directory = tmp_path / "rollout_eval_data"
    directory.mkdir()
    # A higher Pass@1 alone cannot win. Each benchmark has equal weight.
    save_validation_metrics(directory, 50, metrics(0.4, 0.4, 0.4))
    winner = metrics(0.1, 0.3, 0.7)
    winner["val-core/aime/reward/pass@32"] = 1.0
    winner["val-aux/aime/reward/pass@8"] = 0.9
    save_validation_metrics(directory, 900, winner)
    for step in (0, 25, 942, 950):
        save_validation_metrics(directory, step, metrics(1, 1, 1))
        assert not (directory / f"{step}.metrics.json").exists()

    actor = tmp_path / "global_step_900/actor"
    actor.mkdir(parents=True)
    command = [sys.executable, str(RECIPE / "select_checkpoint.py"), str(tmp_path)]
    (actor / "config.json").write_text("{}")
    (actor / "model_world_size_2_rank_0.pt").write_bytes(b"weights")
    last_shard = actor / "model_world_size_2_rank_1.pt"
    last_shard.touch()
    assert "incomplete FSDP" in subprocess.run(command, capture_output=True, text=True).stderr
    last_shard.write_bytes(b"weights")
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    tracker.write_text("850")
    assert "not finished saving" in subprocess.run(command, capture_output=True, text=True).stderr
    tracker.write_text("900")
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    assert result.stdout.strip() == str(actor)
    assert "Pass@1 10.00%  Pass@8 40.00%  Pass@32 75.00%  AVG 41.67%" in result.stderr
    save_validation_metrics(directory, 100, winner)
    assert select_checkpoint(tmp_path)[0] == 100
    # The winning weights were removed. Never silently choose a surviving checkpoint.
    assert subprocess.run(command, capture_output=True).returncode != 0


def test_incomplete_validation(tmp_path):
    directory = tmp_path / "rollout_eval_data"
    directory.mkdir()
    partial = metrics(0.4, 0.6, 0.8)
    del partial["val-core/minerva/reward/pass@32"]
    save_validation_metrics(directory, 50, partial)
    with pytest.raises(ValueError, match="No six-benchmark evaluations"):
        select_checkpoint(tmp_path)
    (directory / "50.jsonl").touch()
    save_validation_metrics(directory, 100, metrics(0.3, 0.5, 0.9))
    with pytest.raises(ValueError, match="Missing six-benchmark metrics for round 50"):
        select_checkpoint(tmp_path)
