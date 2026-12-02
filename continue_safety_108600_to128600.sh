#!/usr/bin/env bash
# Continue the confirmed 0542 checkpoint for 100 iterations with normal starts.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --check ) ]]; then
  echo 'Usage: ./continue_safety_108600_to128600.sh [--check]' >&2
  exit 2
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHUSHOGI_EVAL_POLICY=legal
source_run='az/data/safety_88600_to108600'
command=( "$PYTHON" az/continue_training.py
  --source "$source_run/main" --iteration 542
  --iterations 100 --evaluate-every 20
  --safe-sampling --safe-policy --proof-aware-eval --royal-filter-eval
  --seed 20261120 --evaluation-seed 202614000
  --az "$source_run/bin/chushogi-az" --gen "$source_run/bin/chushogi-gen"
  --out az/data/safety_108600_to128600
)
if [[ "${1:-}" == --check ]]; then command+=( --check ); fi
exec "${command[@]}"
