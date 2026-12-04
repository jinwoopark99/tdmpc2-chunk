#!/usr/bin/env bash
# Drive the remote machine that hosts the tdmpc2_chunk container, from this (local) machine.
# Requires: ssh access to $REMOTE, the repo cloned on the remote at $REMOTE_REPO, tmux on the remote.
#
#   export REMOTE=<ssh host alias>  REMOTE_REPO='~/tdmpc2-chunk'  BRANCH=chunk-diag
#   scripts/remote.sh sync                        # git fetch + checkout + pull on the remote
#   scripts/remote.sh launch smoke scripts/smoke.sh          # run in tmux session "smoke"
#   scripts/remote.sh launch seed1 'SEEDS=1 scripts/run_all.sh'
#   scripts/remote.sh status                      # tmux sessions, GPU, container state
#   scripts/remote.sh attach smoke                # watch a session (detach: Ctrl-b d)
#   scripts/remote.sh fetch                       # copy logs (jsonl/csv/stdout) back to ./tdmpc2/logs
#
# W&B: WANDB_ENTITY / WANDB_PROJECT / WANDB_MODE set locally are forwarded to the remote run.
# The API key is NOT forwarded: run `docker exec -it tdmpc2_chunk wandb login` once on the remote.
set -euo pipefail
: "${REMOTE:?set REMOTE (ssh host)}"
REMOTE_REPO=${REMOTE_REPO:-'~/tdmpc2-chunk'}
BRANCH=${BRANCH:-chunk-diag}
LOCAL_REPO=$(cd "$(dirname "$0")/.." && pwd)
cmd=${1:?usage: remote.sh sync|launch|status|attach|fetch}; shift || true

fwd_env() {
  local out=""
  for v in WANDB_ENTITY WANDB_PROJECT WANDB_MODE STEPS EVAL_FREQ TASK COMPILE SEEDS; do
    if [[ -n "${!v:-}" ]]; then out+="$v=$(printf %q "${!v}") "; fi
  done
  echo "$out"
}

case "$cmd" in
  sync)
    ssh "$REMOTE" "cd $REMOTE_REPO && git fetch origin && git checkout $BRANCH && git pull --ff-only origin $BRANCH && git log --oneline -1" ;;
  launch)
    name=${1:?session name}; shift
    run="$*"
    envs=$(fwd_env)
    prefix=${envs:+export $envs; }
    ssh "$REMOTE" "cd $REMOTE_REPO && docker start tdmpc2_chunk >/dev/null && \
      tmux new-session -d -s $(printf %q "$name") \"$prefix$run; echo '[done]'; exec bash\" && \
      echo launched tmux session $name on $REMOTE" ;;
  status)
    ssh "$REMOTE" "tmux ls 2>/dev/null || echo 'no tmux sessions'; docker ps --filter name=tdmpc2_chunk --format '{{.Names}}: {{.Status}}'; \
      nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader" ;;
  attach)
    ssh -t "$REMOTE" "tmux attach -t ${1:?session name}" ;;
  fetch)
    mkdir -p "$LOCAL_REPO/tdmpc2/logs"
    rsync -av --prune-empty-dirs --include='*/' --include='*.jsonl' --include='*.csv' --include='stdout.log' --exclude='*' \
      "$REMOTE:$REMOTE_REPO/tdmpc2/logs/" "$LOCAL_REPO/tdmpc2/logs/" ;;
  *) echo "unknown command: $cmd" >&2; exit 1 ;;
esac
