#!/usr/bin/env bash
# Set a common starting temperature of 0.9 for this group of models.
set -euo pipefail
START_TAU="${START_TAU:-0.9}"
source "$(dirname -- "${BASH_SOURCE[0]}")/sept_1e7_dsr.sh" "$@"
