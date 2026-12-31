#!/usr/bin/env bash
# Set DATA_DIR=data_user_reasoning for Qwen2.5-7B-Instruct, Qwen3-8B-Base and Phi-4-mini-Instruct.
set -euo pipefail
START_TAU="${START_TAU:-0.9}"
source "$(dirname -- "${BASH_SOURCE[0]}")/sept_1e7_dsr.sh" "$@"
