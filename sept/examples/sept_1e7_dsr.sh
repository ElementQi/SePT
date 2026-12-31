#!/usr/bin/env bash
# Online SePT for Qwen2.5-Math-7B and DeepSeek-Math-7B-Instruct.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

START_TAU="${START_TAU:-0.6}"

# Keep tau_t at 1 and preserve minibatch membership across matched controls.
run_dsr recipe.sept.main_sept \
    "actor_rollout_ref.actor.optim.lr=${LR:-1e-7}" \
    actor_rollout_ref.rollout.n=1 \
    "actor_rollout_ref.rollout.temperature=$START_TAU" \
    actor_rollout_ref.rollout.tau_s_annealing.enable=True \
    actor_rollout_ref.rollout.tau_s_annealing.mode=linear \
    "actor_rollout_ref.rollout.tau_s_annealing.start_tau=$START_TAU" \
    "actor_rollout_ref.rollout.tau_s_annealing.end_tau=${END_TAU:-1.0}" \
    "actor_rollout_ref.rollout.tau_s_annealing.anneal_steps=${ANNEAL_STEPS:-628}" \
    trainer.enable_train_temperature=False \
    trainer.balance_batch=False \
    "$@"
