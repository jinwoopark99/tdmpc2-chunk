#!/usr/bin/env bash
# Main runs (500k agent steps each). Run sequentially; edit to run 2 at a time if GPU memory allows.
set -euo pipefail
cd "$(dirname "$0")"
SEEDS=${SEEDS:-1}
for SEED in $SEEDS; do
  ./run.sh A_base      $SEED mpc=true  chunk=false
  ./run.sh B_noplan    $SEED mpc=false chunk=false
  ./run.sh C_chunk     $SEED mpc=false chunk=true
  ./run.sh D_chunk_mpc $SEED mpc=true  chunk=true
done
