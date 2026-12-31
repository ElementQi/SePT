# Provenance

**[A Model Can Help Itself: Reward-Free Self-Training for LLM Reasoning](https://arxiv.org/abs/2510.18814)**<br>
Mengqi Li, Lei Zhao, Anthony Man-Cho So, Ruoyu Sun, and Xiao Li<br>
[arXiv:2510.18814](https://arxiv.org/abs/2510.18814) · [Citation metadata](CITATION.cff)

## Paper and results

| File | Source and scope |
| --- | --- |
| [SePT.pdf](SePT.pdf) | The authors’ 58-page preprint dated December 31, 2026. |
| [figures/figure1.png](figures/figure1.png) | Both panels of Figure 1 on page 1, rendered with Poppler at 300 DPI, cropped without captions and padded with a 40-pixel white margin. |
| [README.md](README.md) | Base Model and SePT columns from Table 1. The figure groups models by family. The overall mean weights all 11 models equally. |
| [`scripts/reproduce_table1.py`](scripts/reproduce_table1.py) | Recomputes Table 1, paired confidence intervals, family means, and the share of the Pass@1 gain from mixed initial outcomes. |
| [`table1_headline_counts.json`](tests/fixtures/table1_headline_counts.json) | Correct responses in 32 attempts before and after training for each of 16,995 model–question pairs. |

## Project Origin

SePT stands for Self-Evolving Post-Training. Earlier development versions of
this project used the names OnlineSFT and OSFT. The repository was later renamed
to SePT to match the paper terminology.

The [training recipe](sept/recipe/sept/) builds on [verl](https://github.com/verl-project/verl)
at commit [`38d9a88170786a45cb189a08290c4651e6d6f671`](https://github.com/verl-project/verl/commit/38d9a88170786a45cb189a08290c4651e6d6f671).
[Answer verification](sept/verl/utils/reward_score/) draws on the [verl entropy recipe](https://github.com/verl-project/verl-recipe/tree/e7f889574b8301cc0f0fc1d57c6d67f31ffeb689/entropy) and [Math-Verify](https://github.com/huggingface/Math-Verify).

File-level headers and git history are the source of truth for exact
modification history.

## Data and evaluation

[Training data](sept/data/) includes 40,315 DeepScaleR questions and 39,152 OpenThoughts-Math questions from OpenThoughts3-1.2M. Table 1 uses DeepScaleR.
The [user-prompt variant](sept/data_user_reasoning/) appends ` Please reason step by step, and put your final answer within \boxed{}.` to each question.

The six [benchmark files](sept/data/benchmarks/) contain 1,547 questions before filtering. Table 1 evaluates 1,545 of them, including 673 of the 675 OlympiadBench questions. AMC-23 uses `amc23.parquet`. The additional `amc.parquet` in the user-prompt variant is outside this evaluation.

The [math prompt profiles](sept/recipe/sept/prompt_profiles.py) reproduce the rendered questions used for Qwen, Llama, DeepSeek and Phi. The Llama and DeepSeek base models use the user-only SimpleRLZoo format, including the final newline. In the archived inputs, a data-source suffix selected Math-Verify. The public launcher applies the same verifier by model profile and reads the plain questions from `data/`.

The Gemma4 launcher adds the instruction after filtering plain prompts. See the [Gemma4 guide](sept/GEMMA4.md) for the separate training and evaluation environment.

## Licensing

Unless otherwise noted, the following licenses apply.

- Source code is licensed under the Apache License 2.0. See `LICENSE`.
- Paper, documentation, and repository figures authored by the SePT authors are
  licensed under CC BY 4.0. See `LICENSE-DOCS`.
- Third-party code, datasets, and model weights retain their own terms. See
  [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Attribution Request

The Apache License 2.0 requires preservation of applicable copyright, license,
and NOTICE information when redistributing this work or derivative works. The
project also provides `CITATION.cff` so software and papers that build on SePT
can cite the associated research paper accurately.
