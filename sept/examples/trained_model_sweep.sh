#!/usr/bin/env bash
# Set MODEL_PATH to the matching base model and CKPT_PATH to its FSDP actor shards.
# Standalone HuggingFace exports can use base_model_sweep.sh directly.
set -euo pipefail
CKPT_PATH="${CKPT_PATH:?Set CKPT_PATH to the global_step_N/actor directory}"
source "$(dirname -- "${BASH_SOURCE[0]}")/base_model_sweep.sh" \
    "+eval.ckpt_path=\"$CKPT_PATH\"" \
    "$@"
