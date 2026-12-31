"""Exercise the recipe's pure Python helpers without starting the training stack."""

import math
import sys
from pathlib import Path

import pytest


RECIPE = Path(__file__).resolve().parents[1] / "sept/recipe/sept"
sys.path.insert(0, str(RECIPE))
try:
    import core_utils as core
finally:
    sys.path.pop(0)


def test_global_response_token_mean_nll():
    # Only response tokens enter Eq. 2. Short responses here are much less likely.
    batches = ((0.1, 0.2), (0.95, 0.8, 0.7, 0.6, 0.9, 0.85, 0.8))
    losses = [[-math.log(p) for p in batch] for batch in batches]
    full = [loss for batch in losses for loss in batch]
    expected = sum(full) / len(full)
    means = [sum(batch) / len(batch) for batch in losses]
    naive = sum(means) / len(means)
    assert abs(naive - expected) > 0.1

    accumulated = sum(core.compute_global_token_mean_nll(sum(batch), len(full)) for batch in losses)
    weighted = sum(
        mean * core.microbatch_token_mean_weight(len(batch), len(full)) for batch, mean in zip(losses, means)
    )
    assert accumulated == pytest.approx(expected, abs=1e-6)
    assert weighted == pytest.approx(expected, abs=1e-6)
    assert core.compute_global_token_mean_nll(sum(full), len(full)) == pytest.approx(expected, abs=1e-6)
    with pytest.raises(ValueError):
        core.compute_global_token_mean_nll(0, 0)


@pytest.mark.parametrize("start", [0.6, 0.9, 1.0, 1.5, 1.6])
def test_linear_source_temperature(start):
    steps = (1, 150, 300, 629, 900)
    actual = [core.compute_source_temperature(step, start, 1.0, anneal_steps=628) for step in steps]
    expected = [start, (479 * start + 149) / 628, (329 * start + 299) / 628, 1.0, 1.0]
    assert actual == pytest.approx(expected, abs=1e-12)
    assert actual[0] == start
    assert actual[-2:] == [1.0, 1.0]
    assert actual == sorted(actual, reverse=start > 1.0)


@pytest.mark.parametrize("k", [1, 8, 16, 32])
def test_unbiased_pass_at_k(k):
    n = 32
    assert core.unbiased_pass_at_k(n, 0, k) == 0
    assert core.unbiased_pass_at_k(n, n, k) == 1
    assert core.unbiased_pass_at_k(n, 1, k) == k / n
    for c in range(n + 1):
        expected = 1 - math.comb(n - c, k) / math.comb(n, k)
        assert core.unbiased_pass_at_k(n, c, k) == pytest.approx(expected, abs=1e-15)


def test_temperature_grid_includes_endpoints():
    assert core.build_temperature_grid(0.0, 1.6, 0.1) == [i / 10 for i in range(17)]
    assert core.build_temperature_grid(1.0, 2.0, 0.1) == [i / 10 for i in range(10, 21)]


def test_model_profiles():
    expected = {
        "Gemma4": {"Gemma4-E4B-IT": 1.5, "Gemma4-E2B-IT": 1.6},
        "Qwen": {"Qwen2.5-7B": 0.9, "Qwen2.5-7B-Instruct": 0.9, "Qwen2.5-Math-7B": 0.6, "Qwen3-8B-Base": 0.9},
        "Llama": {"Llama-3.1-8B": 0.9, "Llama-3.1-8B-Instruct": 0.9},
        "DeepSeek": {"DeepSeek-Math-7B": 0.9, "DeepSeek-Math-7B-Instruct": 0.6},
        "Phi": {"Phi-4-mini-Instruct": 0.9},
    }
    assert set(core.MODEL_PROFILES) == {name for group in expected.values() for name in group}
    for family, group in expected.items():
        for name, start in group.items():
            profile = core.MODEL_PROFILES[name]
            assert profile["family"] == family
            assert profile["tau_s_start"] == start
            assert profile["tau_s_end"] == 1.0
            assert profile["anneal_steps"] == 628
            assert profile["eval_tau"] == 1.0
            sampler = profile["eval_top_p"], profile["eval_top_k"], profile["eval_max_tokens"]
            assert sampler == ((0.95, 64, 6144) if family == "Gemma4" else (1.0, -1, 3072))
