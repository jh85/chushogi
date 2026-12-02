#!/usr/bin/env bash
# Continue the confirmed safety agent for 100 iterations; --check does not launch.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --check ) ]]; then
  echo 'Usage: ./continue_safety_88600_to108600.sh [--check]' >&2
  exit 2
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHUSHOGI_EVAL_POLICY=legal
experiment='az/data/royal_safety_experiment_84600'
command=( "$PYTHON" az/continue_training.py
  --source "$experiment/branches/safety" --iteration 442
  --iterations 100 --evaluate-every 20
  --safe-sampling --safe-policy --proof-aware-eval --royal-filter-eval
  --evaluation-seed 202612000
  --az "$experiment/bin/chushogi-az" --gen "$experiment/bin/chushogi-gen"
  --out az/data/safety_88600_to108600
)
if [[ "${1:-}" == --check ]]; then command+=( --check ); fi
exec "${command[@]}"
