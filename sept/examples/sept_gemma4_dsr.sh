#!/usr/bin/env bash
# Gemma4 uses a separate Torch / Transformers environment. See sept/GEMMA4.md.
set -euo pipefail
mode="${1:-train}"
[[ $# -eq 0 ]] || shift
case "$mode" in
    train) MAX_TOKENS="${MAX_TOKENS:-3072}" ;;
    eval)  MAX_TOKENS="${MAX_TOKENS:-6144}" ;;
    *) echo "Usage: $0 [train|eval]" >&2; exit 2 ;;
esac
# Gemma appends the instruction after filtering the original question.
DATA_DIR="${DATA_DIR:-data}"
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

launch_example python3 -m torch.distributed.run --standalone --nproc-per-node="$N_GPUS" \
    --module recipe.sept.gemma4 "$mode" --model "$MODEL_PATH" --output "$run_dir" \
    --data "$DATA_DIR" --train-file "$TRAIN_FILE" --max-tokens "$MAX_TOKENS" \
    --steps "${TOTAL_STEPS:-150}" --interval "${TEST_FREQ:-25}" --seed "${SEED:-42}" \
    ${START_TAU:+--start-tau "$START_TAU"} "$@"
