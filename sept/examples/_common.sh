#!/usr/bin/env bash
# Shared by the example launchers. Relative paths resolve from sept/.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a local path or HuggingFace model ID}"
MODEL_PATH="${MODEL_PATH%/}"
defaults=$(python3 -m recipe.sept.prompt_profiles "$MODEL_PATH" "${MODEL_PROFILE:-auto}")
read -r profile data_dir start_tau answer_format <<< "$defaults"
DATA_DIR="${DATA_DIR:-$data_dir}"
profile_args=("++data.model_profile=$profile")
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
N_GPUS="${N_GPUS:-8}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1024}"
MAX_TOKENS="${MAX_TOKENS:-3072}"

# For SwanLab, authenticate externally and set LOGGER="['console','swanlab']".
LOGGER="${LOGGER:-console}"

# Reuse RUN_ID to let the online trainer resume from its latest checkpoint.
example="${0##*/}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%d-%H%M%S)-$$}"
run_name="${example%.sh}-$RUN_ID"
run_dir="$OUTPUT_DIR/$run_name"
trainer_args=(
    "hydra.run.dir=\"$run_dir\""
    "trainer.n_gpus_per_node=$N_GPUS"
    "trainer.logger=$LOGGER"
    trainer.project_name=sept
    "trainer.experiment_name=\"$run_name\""
)
training_args=(
    "${trainer_args[@]}"
    "trainer.default_local_dir=\"$run_dir\""
    "trainer.total_epochs=${EPOCHS:-3}"
    "trainer.total_training_steps=${TOTAL_STEPS:-null}"
    "trainer.save_freq=${SAVE_FREQ:-50}"
    "trainer.test_freq=${TEST_FREQ:-50}"
)

TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/deepscaler/train.parquet}"
printf -v benchmarks '"%s",' "$DATA_DIR"/benchmarks/{math500,amc23,aime,aime25,olympiadbench,minerva}.parquet
VAL_FILES="${VAL_FILES:-[${benchmarks%,}]}"

# The offline pair shares one directory and one generation temperature.
SOLUTIONS_DIR="${SOLUTIONS_DIR:-$OUTPUT_DIR/generated_solutions}"
TAU="${TAU:-0.6}"

launch_example() {
    if [[ ${DRY_RUN:-0} == 1 ]]; then
        printf '%q ' "$@"
        printf '\n'
        return
    fi
    exec "$@"
}

# Pass method-specific overrides after the shared DSR settings.
run_dsr() {
    local module=$1
    shift
    launch_example python3 -m "$module" \
        "${training_args[@]}" "${profile_args[@]}" \
        "data.train_files=\"$TRAIN_FILE\"" \
        "data.val_files=$VAL_FILES" \
        "data.train_batch_size=${TRAIN_BATCH_SIZE:-128}" \
        "data.val_batch_size=${VAL_BATCH_SIZE:-256}" \
        "++data.seed=${TRAIN_SEED:-1}" \
        data.filter_overlong_prompts=True \
        "data.max_prompt_length=$MAX_PROMPT_LENGTH" \
        "data.max_response_length=$MAX_TOKENS" \
        "actor_rollout_ref.model.path=\"$MODEL_PATH\"" \
        "actor_rollout_ref.model.use_remove_padding=${REMOVE_PADDING:-True}" \
        actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
        "actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BATCH_SIZE:-64}" \
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO_BATCH_SIZE" \
        actor_rollout_ref.actor.use_kl_loss=False \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$MICRO_BATCH_SIZE" \
        actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
        "actor_rollout_ref.rollout.val_kwargs.n=${VAL_N:-32}" \
        actor_rollout_ref.rollout.val_kwargs.do_sample=True \
        trainer.log_val_generations=0 \
        "trainer.validation_data_dir=\"$run_dir/rollout_eval_data\"" \
        "$@"
}
