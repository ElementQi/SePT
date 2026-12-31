"""Replay Table 1 from paired per-question counts, without model inference."""

import argparse
import hashlib
import json
import os
from math import comb
from pathlib import Path

# Thread pools cost more than they save for the small bootstrap matrices.
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np


FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/table1_headline_counts.json"
FIXTURE_SHA256 = "dca8a7a54d755f5bb0510b466227b48a1a980e3772766d423696486e910969e1"
FAMILIES = {
    "Gemma4": ("Gemma4-E4B-IT", "Gemma4-E2B-IT"),
    "Qwen": ("Qwen2.5-7B", "Qwen2.5-7B-Instruct", "Qwen2.5-Math-7B", "Qwen3-8B-Base"),
    "Llama": ("Llama-3.1-8B", "Llama-3.1-8B-Instruct"),
    "DeepSeek": ("DeepSeek-Math-7B", "DeepSeek-Math-7B-Instruct"),
    "Phi": ("Phi-4-mini-Instruct",),
}
MODELS = tuple(model for group in FAMILIES.values() for model in group)
SIZES = dict(math500=500, amc23=40, aime=30, aime25=30, olympiadbench=673, minerva=272)
N = 32
KS = (1, 8, 32)


def load_counts(check):
    """Load ordered panels. The same index in base and sept identifies a question."""
    raw = FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    if check and hashlib.sha256(raw).hexdigest() != FIXTURE_SHA256:
        raise ValueError("The paired counts fixture has changed")
    data = json.loads(raw)
    if not isinstance(data, dict) or data.keys() != {"n", "panels"}:
        raise ValueError("Invalid paired counts fixture")
    if type(data["n"]) is not int or data["n"] != N:
        raise ValueError(f"Expected {N} draws per question")
    rows = data["panels"]
    if not isinstance(rows, list) or len(rows) != len(MODELS) * len(SIZES):
        raise ValueError("Unexpected number of panels")
    fields = {"model", "benchmark", "base", "sept"}
    panels = {task: np.empty((len(MODELS), size, 2), dtype=int) for task, size in SIZES.items()}
    records = iter(rows)
    for m, model in enumerate(MODELS):
        for task, size in SIZES.items():
            row = next(records)
            if (
                not isinstance(row, dict)
                or row.keys() != fields
                or row["model"] != model
                or row["benchmark"] != task
            ):
                raise ValueError(f"Invalid panel for {model} {task}")
            for arm, key in enumerate(("base", "sept")):
                counts = row[key]
                if (
                    not isinstance(counts, list)
                    or len(counts) != size
                    or any(type(c) is not int or not 0 <= c <= N for c in counts)
                ):
                    raise ValueError(f"Invalid {key} counts for {model} {task}")
                panels[task][m, :, arm] = counts
    return panels


def mixed_split_lookup():
    """Tabulate mixed-group probability and weighted held-out base accuracy."""
    half = N // 2
    probability = np.zeros(N + 1)
    held_out = np.zeros(N + 1)
    for c in range(N + 1):
        # j successes in the first half determine membership. Score the other half.
        for j in range(1, half):
            ways = comb(c, j) * comb(N - c, half - j)
            p = ways / comb(N, half)
            probability[c] += p
            held_out[c] += p * (c - j) / half
    return probability, held_out


def paired_intervals(deltas):
    """Paired, benchmark-stratified 95% bootstrap intervals for each model's AVG gain."""
    rng = np.random.default_rng(42)
    gains = np.zeros((len(MODELS), 20_000))
    for delta in deltas:
        # Each model starts from the same seed. Reuse the resample multiplicities
        # across models and keep the two arms and all three budgets paired.
        n = delta.shape[1]
        batch = 500
        offsets = np.arange(batch)[:, None] * n
        for chunk in np.split(gains, gains.shape[1] // batch, axis=1):
            indices = rng.integers(n, size=(batch, n))
            indices += offsets
            weights = np.bincount(indices.ravel(), minlength=indices.size).reshape(batch, n)
            chunk += delta @ weights.astype(float).T / (n * len(deltas))
    return np.quantile(gains, (0.025, 0.975), axis=1).T


def evaluate(panels):
    # Unbiased Pass@k in percent from the same 32 draws. Pass@16 is separate.
    lookup = np.array([[100 * (1 - comb(N - c, k) / comb(N, k)) for k in (*KS, 16)] for c in range(N + 1)])
    probability, held_out = mixed_split_lookup()
    scores, deltas, contributions = [], [], []
    for counts in panels.values():
        per_question = lookup[counts]
        scores.append(per_question.mean(axis=1))
        deltas.append((per_question[:, :, 1, :3] - per_question[:, :, 0, :3]).mean(axis=2))
        base, sept = counts.transpose(2, 0, 1)
        weight = probability[base]
        contributions.append((weight.mean(), held_out[base].mean(), (weight * sept / N).mean()))

    # Equal benchmark weight regardless of size, then equal weight per model.
    scores = np.stack(scores, axis=1)
    weight, base, sept = np.mean(contributions, axis=0)
    gain = 100 * (sept - base)
    total = (scores[:, :, 1, 0] - scores[:, :, 0, 0]).mean()
    mixed = (100 * weight, 100 * base / weight, 100 * sept / weight, gain, total, 100 * gain / total)
    return scores, paired_intervals(deltas), mixed


def with_avg(scores):
    return np.concatenate((scores[..., :3], scores[..., :3].mean(axis=-1, keepdims=True)), axis=-1)


def print_row(label, pair, interval=None):
    base, sept = with_avg(pair)
    values = " ".join(f"{value:7.1f}" for value in (*base, *sept))
    ci = "" if interval is None else f"  [{interval[0]:.1f}, {interval[1]:.1f}]"
    print(f"{label:26} {values} {sept[3] - base[3]:+7.1f}{ci}")


def report(scores, intervals, mixed, check):
    models = scores.mean(axis=1)
    overall = models.mean(axis=0)
    family_means = {
        name: models[[MODELS.index(m) for m in group]].mean(axis=0) for name, group in FAMILIES.items()
    }
    changes = scores[:, :, 1, :3] - scores[:, :, 0, :3]
    wins = (changes > 0).sum(axis=(0, 1))
    pairs = len(MODELS) * len(SIZES)
    base, sept = with_avg(overall)
    weight, initial, trained, gain, total, share = mixed
    if check:
        # Check before formatting. These checks also run under python -O.
        np.testing.assert_array_equal(scores.shape, (11, 6, 2, 4))
        np.testing.assert_array_equal(
            np.round([base, sept], 2), [[15.59, 37.38, 52.29, 35.09], [27.95, 47.53, 58.93, 44.80]]
        )
        np.testing.assert_array_equal(
            np.round([base[0], sept[0], base[3], sept[3]], 1), [15.6, 28.0, 35.1, 44.8]
        )
        np.testing.assert_array_equal(np.round(sept - base, 1), [12.4, 10.1, 6.6, 9.7])
        np.testing.assert_array_equal(
            np.round(intervals, 1),
            [
                [19.5, 25.8],
                [14.5, 19.8],
                [13.9, 18.5],
                [1.0, 4.1],
                [14.0, 19.6],
                [6.8, 11.5],
                [4.9, 8.5],
                [2.0, 5.8],
                [3.6, 7.5],
                [1.1, 4.5],
                [1.8, 5.5],
            ],
        )
        np.testing.assert_array_equal(wins, [66, 61, 55])
        np.testing.assert_array_equal((changes == 0).sum(axis=(0, 1)), [0, 0, 5])
        np.testing.assert_array_equal((models[:, 1, :3] > models[:, 0, :3]).sum(axis=0), [11] * 3)
        np.testing.assert_array_equal(np.round([overall[1, 3], base[2]], 2), [53.14, 52.29])
        np.testing.assert_equal(int((models[:, 1, 3] >= models[:, 0, 2]).sum()), 6)
        np.testing.assert_array_equal(np.round(mixed[:5], 2), [42.62, 29.56, 52.33, 9.70, 12.36])
        np.testing.assert_equal(round(float(share), 1), 78.5)
        np.testing.assert_array_equal(
            np.round(with_avg(np.array(list(family_means.values())))[:, :, 3], 1),
            [[41.0, 60.9], [42.7, 53.9], [23.3, 28.6], [21.4, 25.6], [43.4, 47.0]],
        )

    print("Table 1   Scores in percent, AVG gain and paired 95% interval in pp")
    methods = f"{'':27}{'Base Model':^32}{'SePT':^32}".rstrip()
    columns = "  Pass@1  Pass@8 Pass@32     AVG" * 2 + "    Gain"
    print(methods)
    print(f"{'Model':26}{columns}  95% CI")
    for model, pair, interval in zip(MODELS, models, intervals):
        print_row(model, pair, interval)
    print_row("Mean over models", overall)
    print("\nFamily means")
    for family, pair in family_means.items():
        print_row(family, pair)
    print("\nModel and benchmark scores")
    print(methods)
    print(f"{'Benchmark':26}{columns}")
    for model, panel in zip(MODELS, scores):
        print(model)
        for task, pair in zip(SIZES, panel):
            print_row(f"  {task}", pair)

    print(
        f"\nPass@1 {base[0]:.1f}% → {sept[0]:.1f}%    AVG {base[3]:.1f}% → {sept[3]:.1f}% "
        f"({sept[3] - base[3]:+.1f} pp)"
    )
    print("Strict gains   " + "   ".join(f"Pass@{k} {w}/{pairs}" for k, w in zip(KS, wins)))
    comparison = ">" if overall[1, 3] > base[2] else "<="
    print(f"SePT Pass@16 {overall[1, 3]:.2f}% {comparison} Base Model Pass@32 {base[2]:.2f}%")
    print(
        f"Mixed outcomes (16/16 split)   {weight:.2f}% weight   {initial:.2f}% → {trained:.2f}%   "
        f"{gain:.2f} / {total:.2f} pp = {share:.1f}% of the Pass@1 gain"
    )
    if check:
        print("Table 1 checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the fixture and reported metrics")
    args = parser.parse_args()
    report(*evaluate(load_counts(args.check)), check=args.check)


if __name__ == "__main__":
    main()
