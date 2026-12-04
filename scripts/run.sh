#!/usr/bin/env bash
# Launcher for train.py. On the host it runs inside the tdmpc2_chunk container (docker exec);
# inside the container it runs directly.
# Usage: scripts/run.sh <exp_name> <seed> [extra hydra args...]
#   scripts/run.sh A_base      1 mpc=true  chunk=false
#   scripts/run.sh B_noplan    1 mpc=false chunk=false
#   scripts/run.sh C_chunk     1 mpc=false chunk=true
#   scripts/run.sh D_chunk_mpc 1 mpc=true  chunk=true
# Env vars: STEPS (default 500000), EVAL_FREQ (25000), TASK (dog-trot), COMPILE (false),
#           REPO_IN_CONTAINER (default: /workspace/<repo path relative to $HOME>)
#           WANDB_ENTITY, WANDB_PROJECT: if both set, log to W&B (group = <task>-<exp_name>, run name = seed).
#             Login once inside the container (`docker exec -it tdmpc2_chunk wandb login`)
#             or export WANDB_API_KEY on the host (passed through, never written to disk by this script).
#           WANDB_MODE=offline: log locally, upload later with `wandb sync`.
set -euo pipefail
EXP=$1; SEED=$2; shift 2
REPO_HOST=$(cd "$(dirname "$0")/.." && pwd)
REPO_IN_CONTAINER=${REPO_IN_CONTAINER:-/workspace/${REPO_HOST#$HOME/}}
STEPS=${STEPS:-500000}; EVAL_FREQ=${EVAL_FREQ:-25000}; TASK=${TASK:-dog-trot}; COMPILE=${COMPILE:-false}
WANDB_ARGS="enable_wandb=false"
if [[ -n "${WANDB_ENTITY:-}" && -n "${WANDB_PROJECT:-}" ]]; then
  WANDB_ARGS="enable_wandb=true wandb_entity=$WANDB_ENTITY wandb_project=$WANDB_PROJECT"
fi
DOCKER_ENV=()
for v in WANDB_API_KEY WANDB_MODE; do
  if [[ -n "${!v:-}" ]]; then DOCKER_ENV+=(-e "$v"); fi
done
LOG_DIR="$REPO_HOST/tdmpc2/logs/$TASK/$SEED/$EXP"
mkdir -p "$LOG_DIR"
TRAIN_CMD="python train.py task=$TASK steps=$STEPS eval_freq=$EVAL_FREQ seed=$SEED exp_name=$EXP \
  $WANDB_ARGS save_video=false compile=$COMPILE $*"
if [[ -f /.dockerenv ]] || ! command -v docker >/dev/null 2>&1; then
  # Already inside the container: run directly from this checkout
  echo "[run.sh] inside container: $REPO_HOST/tdmpc2"
  (cd "$REPO_HOST/tdmpc2" && eval "$TRAIN_CMD") 2>&1 | tee "$LOG_DIR/stdout.log"
else
  # On the host: run inside the tdmpc2_chunk container
  docker exec ${DOCKER_ENV[@]+"${DOCKER_ENV[@]}"} tdmpc2_chunk bash -lc "cd $REPO_IN_CONTAINER/tdmpc2 && $TRAIN_CMD" 2>&1 | tee "$LOG_DIR/stdout.log"
fi
