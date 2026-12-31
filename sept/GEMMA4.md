# Gemma 4 training and evaluation

Use this launcher for Gemma 4 E4B-IT and E2B-IT. It runs the SePT update with
PyTorch FSDP2 and native Transformers generation. The paper used vLLM 0.24.0
for generation. The two engines draw different samples even with the same seed.

## Setup

Run from the repository root with access to the Google checkpoint. Use a
separate environment for Gemma 4. The training defaults target eight 80 GB
GPUs with BF16 support. Allow space for six FP32 actor exports and two
optimizer states during checkpoint replacement, about 300 GB for E4B before
evaluation logs. The example uses the public data layout under `sept/data/`.
Set `DATA_DIR` to the absolute path of an equivalent prepared directory
if your checkout omits the Parquet files.

```bash
python3.12 -m venv "$HOME/.venvs/sept-gemma4"
source "$HOME/.venvs/sept-gemma4/bin/activate"
python -m pip install -r sept/requirements-gemma4.txt
export MODEL_PATH=google/gemma-4-E4B-it
export OUTPUT_DIR="$PWD/outputs"
```

To use E2B, set `MODEL_PATH=google/gemma-4-E2B-it`. An absolute path to a
downloaded checkpoint works too. The loader reads the text configuration and
maps the language weights directly into a causal LM. The vision and audio
weights are unused. The native tokenizer and stop tokens are preserved.

## Train and select a checkpoint

```bash
RUN_ID=run1 DRY_RUN=1 bash sept/examples/sept_gemma4_dsr.sh train
RUN_ID=run1 bash sept/examples/sept_gemma4_dsr.sh train
```

The launcher reads plain questions from `sept/data/`, filters prompts longer
than 1,024 tokens, then adds the reasoning and boxed-answer instruction to the
user message. Each epoch uses the original multi-worker sampler's question
order and drops the last incomplete batch. Each round samples 128 responses,
balances prompt and response lengths across ranks, then uses each rank's
first and second halves for two 64-response updates. Sampling starts at 1.5 for E4B and 1.6 for
E2B and moves toward 1 over 628 intervals. Training uses temperature 1.

The first three-epoch runs evaluated every 25 rounds and peaked at round
150 for both models. The launcher defaults to that 150-round budget, as in
the repeated runs. Set `TOTAL_STEPS=942` for three full epochs on DeepScaleR.
Each check uses 32 draws per question at temperature 1 with full-vocabulary
sampling and a 3,072-token limit. The launcher evaluates every 25 rounds and
at the final round, then writes the earliest round with the highest six-benchmark AVG to
`selected_step.txt`. After the first checkpoint, reuse the same command and
run ID to resume. If training stopped before that checkpoint, start a new run ID.
The latest actor and `latest.pt` restore model, optimizer, random states,
question order and round. The round determines the learning rate and
sampling temperature.

## Final matched evaluation

```bash
run="$OUTPUT_DIR/sept_gemma4_dsr-run1"
step=$(cat "$run/selected_step.txt")
RUN_ID=base bash sept/examples/sept_gemma4_dsr.sh eval
RUN_ID=trained MODEL_PATH="$run/global_step_$step/actor" bash sept/examples/sept_gemma4_dsr.sh eval
```

Both evaluations use 32 draws, temperature 1, top-p 0.95, top-k 64 and up
to 6,144 response tokens. The default seed is 42. Use a fresh run ID for
each evaluation. Each output directory contains `metrics.json` with scores
as fractions and one `responses-*.jsonl` file per rank.

For a two-process CPU test with a tiny randomly initialized model, install
`pytest` and run `TEST_GEMMA4=1 python -m pytest tests/test_gemma4.py`.
The test checks training, selection, interrupted versus continuous training
and reloading a text-only actor for final evaluation.
