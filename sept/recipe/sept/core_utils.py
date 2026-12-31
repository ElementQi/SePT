"""SePT schedules, estimators and DSR settings. Importing this module needs only Python."""

from __future__ import annotations

from fractions import Fraction
from math import comb, isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def compute_source_temperature(step: int, start_tau: float, end_tau: float, anneal_steps: int) -> float:
    """Interpolate over a fixed number of intervals, starting at round one."""
    if step < 1 or anneal_steps < 1:
        raise ValueError("step and anneal_steps must be positive")
    if not all(isfinite(tau) and tau > 0 for tau in (start_tau, end_tau)):
        raise ValueError("Source temperatures must be positive and finite")
    if step - 1 >= anneal_steps:
        return end_tau
    return start_tau + (end_tau - start_tau) * ((step - 1) / anneal_steps)


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Probability that a size-k subset contains at least one of c correct draws."""
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("Expected 0 <= c <= n and 1 <= k <= n")
    # Subtract integer counts before dividing to avoid cancellation for rare successes.
    total = comb(n, k)
    return (total - comb(n - c, k)) / total


def build_temperature_grid(start: float, end: float, step: float) -> list[float]:
    """Return all ticks through end, interpreting the inputs as decimal literals."""
    first, last, stride = (Fraction(str(value)) for value in (start, end, step))
    if stride <= 0 or last < first:
        raise ValueError("Expected step > 0 and end >= start")
    intervals = (last - first) // stride
    return [float(first + i * stride) for i in range(intervals + 1)]


def compute_global_token_mean_nll(
    token_nll_sum: float | Tensor, total_response_tokens: float | Tensor
) -> float | Tensor:
    """Eq. 2 uses one response-token denominator for the entire optimizer minibatch."""
    if total_response_tokens <= 0:
        raise ValueError("The optimizer minibatch must contain response tokens")
    return token_nll_sum / total_response_tokens


def microbatch_token_mean_weight(
    microbatch_tokens: float | Tensor, global_minibatch_tokens: float | Tensor
) -> float | Tensor:
    """Weight a local token mean before accounting for distributed gradient averaging."""
    if not 0 <= microbatch_tokens <= global_minibatch_tokens:
        raise ValueError("Invalid microbatch response-token count")
    return compute_global_token_mean_nll(microbatch_tokens, global_minibatch_tokens)


def _profile(family, start, prompt_role, answer_format="boxed", template="native"):
    gemma = family == "Gemma4"
    return {
        "family": family,
        "tau_s_start": start,
        "tau_s_end": 1.0,
        "anneal_steps": 628,
        "train_max_tokens": 3072,
        "eval_max_tokens": 6144 if gemma else 3072,
        "eval_tau": 1.0,
        "eval_top_p": 0.95 if gemma else 1.0,
        "eval_top_k": 64 if gemma else -1,
        "prompt_role": prompt_role,
        "answer_format": answer_format,
        "template": template,
    }


# Final matched evaluation. Checkpoint selection uses 3,072 tokens and no filters
# for every family. The prompt role indicates where to put the reasoning instruction.
MODEL_PROFILES = {
    "Gemma4-E4B-IT": _profile("Gemma4", 1.5, "user", template="native_text_only"),
    "Gemma4-E2B-IT": _profile("Gemma4", 1.6, "user", template="native_text_only"),
    "Qwen2.5-7B": _profile("Qwen", 0.9, "system", template="qwen_math"),
    "Qwen2.5-7B-Instruct": _profile("Qwen", 0.9, "user", template="keep_system_message"),
    "Qwen2.5-Math-7B": _profile("Qwen", 0.6, "system"),
    "Qwen3-8B-Base": _profile("Qwen", 0.9, "user"),
    "Llama-3.1-8B": _profile("Llama", 0.9, "user", "unrestricted", "simplerlzoo"),
    "Llama-3.1-8B-Instruct": _profile("Llama", 0.9, "system", template="omit_date_and_knowledge_cutoff"),
    "DeepSeek-Math-7B": _profile("DeepSeek", 0.9, "user", "unrestricted", "simplerlzoo"),
    "DeepSeek-Math-7B-Instruct": _profile("DeepSeek", 0.6, "system", template="deepseek_math"),
    "Phi-4-mini-Instruct": _profile("Phi", 0.9, "user"),
}
