#!/usr/bin/env bash
# One response per DSR prompt. At TAU=0.6, offline_train.sh reads
# outputs/generated_solutions/solutions_tau0s6.parquet by default.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

launch_example python3 -m recipe.sept.generate_solutions \
    "hydra.run.dir=\"$run_dir\"" \
    "trainer.n_gpus_per_node=$N_GPUS" \
    "data.path=\"$TRAIN_FILE\"" \
    "data.output_dir=\"$SOLUTIONS_DIR\"" \
    "${profile_args[@]}" data.prompt_key=prompt \
    data.return_raw_chat=True \
    data.n_samples=1 \
    data.filter_overlong_prompts=True \
    "++data.max_prompt_length=$MAX_PROMPT_LENGTH" \
    "data.batch_size=${BATCH_SIZE:-256}" \
    "model.path=\"$MODEL_PATH\"" \
    "rollout.prompt_length=$MAX_PROMPT_LENGTH" \
    "rollout.response_length=$MAX_TOKENS" \
    "eval.taus=[$TAU]" \
    "$@"
