#!/usr/bin/env bash
# SePT-EM keeps the online refresh and 0.6 to 1.0 schedule. Only the loss changes.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/sept_1e7_dsr.sh" \
    actor_rollout_ref.actor.policy_loss_type=entropy_minimization \
    actor_rollout_ref.actor.entropy_loss_coeff=1.0 \
    "$@"
