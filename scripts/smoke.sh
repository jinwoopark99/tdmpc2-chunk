#!/usr/bin/env bash
# Short (20k step) checks for Stage 0-2. Run from the host. Each line is independent.
set -euo pipefail
cd "$(dirname "$0")"
export STEPS=20000 EVAL_FREQ=10000
# Stage 0: original code path (all new flags off)
./run.sh smoke 1 diag=false
# Stage 1: diag must not change learning (compare episode_reward with smoke)
./run.sh smoke_diag 1 diag=true mpc=true chunk=false
# Stage 2: chunk=true horizon=1 mpc=false should match B (mpc=false, chunk=false) at 20k
./run.sh smoke_B_noplan 1 mpc=false chunk=false
./run.sh smoke_chunk_h1 1 mpc=false chunk=true horizon=1
# Stage 2: chunk paths run without errors / NaN
./run.sh smoke_C 1 mpc=false chunk=true
./run.sh smoke_D 1 mpc=true  chunk=true
