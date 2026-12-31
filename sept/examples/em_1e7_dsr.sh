#!/usr/bin/env bash
# EM-FT minimizes token entropy with fixed sampling and training temperatures.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

run_dsr recipe.sept.main_sept \
    "actor_rollout_ref.actor.optim.lr=${LR:-1e-7}" \
    actor_rollout_ref.actor.policy_loss_type=entropy_minimization \
    actor_rollout_ref.actor.entropy_loss_coeff=1.0 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.tau_s_annealing.enable=False \
    trainer.enable_train_temperature=False \
    trainer.balance_batch=False \
    "$@"
