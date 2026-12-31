#!/usr/bin/env bash
# Use a text-only Gemma4 checkpoint and DATA_DIR=data_user_reasoning.
# Set START_TAU=1.6 for E2B-IT. See README.md for the final evaluation sampler.
set -euo pipefail
START_TAU="${START_TAU:-1.5}"
TOTAL_STEPS="${TOTAL_STEPS:-150}"
SAVE_FREQ="${SAVE_FREQ:-25}"
TEST_FREQ="${TEST_FREQ:-25}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
REMOVE_PADDING=False
source "$(dirname -- "${BASH_SOURCE[0]}")/sept_1e7_dsr.sh" \
    actor_rollout_ref.actor.strategy=fsdp2 \
    critic.strategy=fsdp2 \
    actor_rollout_ref.model.use_fused_kernels=False \
    "$@"
