#!/usr/bin/env bash
# Continue checkpoint 0642 for 100 iterations using the established training engine.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --check ) ]]; then
  echo 'Usage: ./continue_safety_128600_to148600.sh [--check]' >&2
  exit 2
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHUSHOGI_EVAL_POLICY=legal
source_run='az/data/safety_108600_to128600'
command=( "$PYTHON" az/continue_training.py
  --source "$source_run/main" --iteration 642
  --iterations 100 --evaluate-every 20
  --safe-sampling --safe-policy --proof-aware-eval --royal-filter-eval
  --seed 20261124 --evaluation-seed 202615000
  --az "$source_run/bin/chushogi-az" --gen "$source_run/bin/chushogi-gen"
  --out az/data/safety_128600_to148600
)
if [[ "${1:-}" == --check ]]; then command+=( --check ); fi
exec "${command[@]}"
