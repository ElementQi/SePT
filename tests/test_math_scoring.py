"""Check scorer selection without importing the GPU training stack."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


def test_profile_scorer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "sept"))
    from recipe.sept.math_scoring import MODEL_PROFILES, profile_scorer

    unrestricted = {name for name in MODEL_PROFILES if profile_scorer(name)}
    assert unrestricted == {"Llama-3.1-8B", "DeepSeek-Math-7B"}
    assert profile_scorer(None) is None
    assert profile_scorer("Llama-3.1-8B", {"path": "custom.py"}) is None

    # Exercise the same file and keyword interface that verl loads on each worker.
    verify = Mock(return_value=1.0)
    monkeypatch.setitem(sys.modules, "verl.utils.reward_score.math_verify", SimpleNamespace(compute_score=verify))
    scorer = profile_scorer("DeepSeek-Math-7B", {"path": None})
    score = runpy.run_path(scorer["path"])[scorer["name"]]
    assert score(data_source="aime", solution_str="The answer is 42.", ground_truth="42", extra_info={}) == 1.0
    verify.assert_called_once_with("The answer is 42.", "42")
