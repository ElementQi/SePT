#!/usr/bin/env bash
# Draw fresh responses from the initial weights with SePT's prompt order and schedule.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/sept_1e7_dsr.sh" \
    trainer.freeze_generator=True \
    "$@"
