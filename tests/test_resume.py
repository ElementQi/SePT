"""Exercise resume decisions without importing the GPU training stack."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sept"))
try:
    from recipe.sept.resume import check_run_recipe, should_validate_on_start, validation_output_dir
finally:
    sys.path.pop(0)


def test_resume_checks_data_and_settings(tmp_path):
    train = tmp_path / "train.parquet"
    val = tmp_path / "validation.parquet"
    train.write_bytes(b"questions")
    val.write_bytes(b"benchmarks")
    trainer = {"default_local_dir": str(tmp_path), "resume_mode": "auto"}
    policy = {"model": {"path": "base"}, "actor": {"token_mean_scope": "microbatch"}, "rollout": {}}
    data = {"train_files": str(train), "val_files": [str(val)], "model_profile": "Llama-3.1-8B"}
    config = {"trainer": trainer, "data": data, "actor_rollout_ref": policy}
    check_run_recipe(config)
    trainer.update(total_training_steps=900, logger="console")
    check_run_recipe(config)
    policy["actor"]["token_mean_scope"] = "minibatch"
    with pytest.raises(ValueError, match="actor.*RUN_ID"):
        check_run_recipe(config)
    policy["actor"]["token_mean_scope"] = "microbatch"
    val.write_bytes(b"different benchmarks at the same path")
    with pytest.raises(ValueError, match="val_files.*RUN_ID"):
        check_run_recipe(config)
    trainer["val_only"] = True
    check_run_recipe(config)


@pytest.mark.parametrize("step", [0, 50])
def test_resume_reuses_only_complete_validation(tmp_path, step):
    config = {"validation_data_dir": str(tmp_path), "resume_mode": "auto"}
    path = tmp_path / f"{step}.jsonl"
    row = json.dumps({"step": step, "input": "question", "output": "response", "score": 0}) + "\n"
    assert should_validate_on_start(config, step, 2)
    for data in ("", row, row + row[:-2], row + "{}", row * 3):
        path.write_text(data)
        assert should_validate_on_start(config, step, 2)
    path.write_text(row * 2)
    assert not should_validate_on_start(config, step, 2)
    assert should_validate_on_start(dict(config, resume_mode="disable"), step, 2)
    assert should_validate_on_start(dict(config, val_only=True, val_before_train=False), step, 2)
    assert not should_validate_on_start(dict(config, val_before_train=False), step + 1, 2)


def test_explicit_evaluation_keeps_existing_results(tmp_path):
    assert validation_output_dir(tmp_path, 50) == tmp_path
    (tmp_path / "50.jsonl").write_text("previous results")
    output = Path(validation_output_dir(tmp_path, 50))
    assert output.parent == tmp_path and output.is_dir()
    assert Path(validation_output_dir(tmp_path, 50)) != output
