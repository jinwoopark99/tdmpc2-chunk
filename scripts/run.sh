#!/usr/bin/env bash
# Host-side launcher: runs train.py inside the tdmpc2_chunk container.
# Usage: scripts/run.sh <exp_name> <seed> [extra hydra args...]
#   scripts/run.sh A_base      1 mpc=true  chunk=false
#   scripts/run.sh B_noplan    1 mpc=false chunk=false
#   scripts/run.sh C_chunk     1 mpc=false chunk=true
#   scripts/run.sh D_chunk_mpc 1 mpc=true  chunk=true
# Env vars: STEPS (default 500000), EVAL_FREQ (25000), TASK (dog-trot), COMPILE (false),
#           REPO_IN_CONTAINER (default: /workspace/<repo path relative to $HOME>)
set -euo pipefail
EXP=$1; SEED=$2; shift 2
REPO_HOST=$(cd "$(dirname "$0")/.." && pwd)
REPO_IN_CONTAINER=${REPO_IN_CONTAINER:-/workspace/${REPO_HOST#$HOME/}}
STEPS=${STEPS:-500000}; EVAL_FREQ=${EVAL_FREQ:-25000}; TASK=${TASK:-dog-trot}; COMPILE=${COMPILE:-false}
LOG_DIR="$REPO_HOST/tdmpc2/logs/$TASK/$SEED/$EXP"
mkdir -p "$LOG_DIR"
docker exec tdmpc2_chunk bash -lc "cd $REPO_IN_CONTAINER/tdmpc2 && python train.py \
  task=$TASK steps=$STEPS eval_freq=$EVAL_FREQ seed=$SEED exp_name=$EXP \
  enable_wandb=false save_video=false compile=$COMPILE $*" 2>&1 | tee "$LOG_DIR/stdout.log"
