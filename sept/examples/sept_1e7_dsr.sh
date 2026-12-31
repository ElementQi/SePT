#!/usr/bin/env bash
# Online SePT for the Qwen, DeepSeek, Llama and Phi models in Table 1.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_common.sh"

START_TAU="${START_TAU:-$start_tau}"

# The nine Table 1 runs balance by length and average local token means.
case "${TABLE1_RECIPE:-0}" in
    0) mean_scope=minibatch; balance=False ;;
    1) mean_scope=microbatch; balance=True ;;
    *) echo "TABLE1_RECIPE must be 0 or 1" >&2; exit 2 ;;
esac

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
    "actor_rollout_ref.actor.token_mean_scope=$mean_scope" \
    "trainer.balance_batch=$balance" \
    "$@"
