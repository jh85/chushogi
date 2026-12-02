#!/usr/bin/env bash
# Continue checkpoint 0742 for 100 iterations using the established training engine.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --check ) ]]; then
  echo 'Usage: ./continue_safety_148600_to168600.sh [--check]' >&2
  exit 2
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHUSHOGI_EVAL_POLICY=legal
source_run='az/data/safety_128600_to148600'
command=( "$PYTHON" az/continue_training.py
  --source "$source_run/main" --iteration 742
  --iterations 100 --evaluate-every 20
  --safe-sampling --safe-policy --proof-aware-eval --royal-filter-eval
  --seed 20261128 --evaluation-seed 202616000
  --az "$source_run/bin/chushogi-az" --gen "$source_run/bin/chushogi-gen"
  --out az/data/safety_148600_to168600
)
if [[ "${1:-}" == --check ]]; then command+=( --check ); fi
exec "${command[@]}"
