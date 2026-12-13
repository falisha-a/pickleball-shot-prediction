#!/bin/sh
# Overnight: whole-video pose for G35, then G30. Rerunning this continues where it stopped.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/Users/maia/miniconda3/envs/pickle-mps/bin/python}
run() { for try in 1 2 3 4 5; do "$PY" -u scripts/run_full_pose.py "$@" && return 0; echo "retry $try: $*"; sleep 60; done; }
run --game G35
run --game G30 --start 1593
{
  echo "# Overnight status (automatic), $(date)"
  for g in G35 G30; do
    n=$(ls outputs/full_pose/$g/chunk_*.npz 2>/dev/null | grep -vc tmp)
    [ -f outputs/full_pose/$g/DONE ] && s=finished || s="NOT finished"
    echo "- $g: $s, $n chunks saved"
  done
} > outputs/overnight_status.md
