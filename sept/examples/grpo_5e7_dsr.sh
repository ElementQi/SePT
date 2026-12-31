#!/usr/bin/env bash
# GRPO scores against reference answers. The default round draws 128 x 8 responses.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

run_dsr verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    "actor_rollout_ref.actor.optim.lr=${LR:-5e-7}" \
    "actor_rollout_ref.rollout.n=${ROLLOUT_N:-8}" \
    actor_rollout_ref.rollout.temperature=1.0 \
    "$@"
