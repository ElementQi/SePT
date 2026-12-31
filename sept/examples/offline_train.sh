#!/usr/bin/env bash
# Run generate_solutions.sh first with the same OUTPUT_DIR and TAU.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

# Mirror the generator's float formatting, including TAU=1 and TAU=0.60.
tau_tag=$(python3 -c 'import sys; print(str(float(sys.argv[1])).replace(".", "s"))' "$TAU")
SOLUTIONS_FILE="${SOLUTIONS_FILE:-$SOLUTIONS_DIR/solutions_tau${tau_tag}.parquet}"
# Set VAL_FILE to held-out pairs to measure out-of-sample loss.
VAL_FILE="${VAL_FILE:-$SOLUTIONS_FILE}"

if [[ $profile != null ]]; then
    profile_args+=("data.custom_cls.path=$PWD/recipe/sept/profile_datasets.py" data.custom_cls.name=MathSFTDataset)
fi

launch_example torchrun --standalone --nnodes=1 --nproc_per_node="$N_GPUS" \
    -m verl.trainer.fsdp_sft_trainer \
    "${training_args[@]}" "${profile_args[@]}" \
    "data.train_files=\"$SOLUTIONS_FILE\"" \
    "data.val_files=\"$VAL_FILE\"" \
    data.prompt_key=prompt \
    data.response_key=response \
    "data.train_batch_size=${TRAIN_BATCH_SIZE:-128}" \
    "data.micro_batch_size_per_gpu=$MICRO_BATCH_SIZE" \
    "data.max_length=${MAX_LENGTH:-4096}" \
    data.truncation=right \
    "model.partial_pretrain=\"$MODEL_PATH\"" \
    model.fsdp_config.model_dtype=bf16 \
    "optim.lr=${LR:-1e-5}" \
    optim.warmup_steps_ratio=0.01 \
    "$@"
