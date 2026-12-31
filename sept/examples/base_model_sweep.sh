#!/usr/bin/env bash
# Sweep a base model or standalone HuggingFace export over the six benchmarks.
# Set START_TAU and END_TAU to the same value for one temperature.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

launch_example python3 -m recipe.sept.tau_sweep \
    "${trainer_args[@]}" \
    "trainer.validation_data_dir=\"$run_dir\"" \
    trainer.log_val_generations=0 \
    eval.taus=null \
    "eval.tau_range.start=${START_TAU:-0.0}" \
    "eval.tau_range.end=${END_TAU:-1.6}" \
    "eval.tau_range.step=${STEP_TAU:-0.1}" \
    "data.val_files=$VAL_FILES" \
    "${profile_args[@]}" data.prompt_key=prompt \
    "data.n_samples=${N_SAMPLES:-32}" \
    "data.batch_size=${BATCH_SIZE:-256}" \
    "++data.max_prompt_length=$MAX_PROMPT_LENGTH" \
    "model.path=\"$MODEL_PATH\"" \
    reward_model.launch_reward_fn_async=True \
    "rollout.prompt_length=$MAX_PROMPT_LENGTH" \
    "rollout.response_length=$MAX_TOKENS" \
    "rollout.top_p=${TOP_P:-1.0}" \
    "rollout.top_k=${TOP_K:--1}" \
    "$@"
