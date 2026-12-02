#!/usr/bin/env bash
# Resume 100 iterations: optimizer steps 64,600 -> 84,600.
# Preserves replay, both optimizer states, and the learning-rate schedule.
# Usage: ./continue_hybrid_64600_to84600.sh [--check]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --check ) ]]; then
  echo 'Usage: ./continue_hybrid_64600_to84600.sh [--check]' >&2
  exit 2
fi
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CHUSHOGI_EVAL_POLICY=legal

source_run='az/data/hybrid_44600_to64600/main'
engine='az/data/hybrid_44600_to64600/bin/chushogi-az'
out='az/data/hybrid_64600_to84600'
python="${PYTHON:-python3}"
for path in "$source_run/ckpt/iter_0322.pt" "$source_run/loop_config.json"; do
  [[ -r "$path" ]] || { echo "Missing input: $path" >&2; exit 1; }
done
for path in "$python" "$engine" './chushogi-gen'; do
  [[ -x "$path" ]] || { echo "Missing executable: $path" >&2; exit 1; }
done
if [[ -e "$out" ]]; then
  echo "Output already exists: $out. Inspect status.json before launching again." >&2
  exit 1
fi
command=( "$python" az/continue_training.py
  --source "$source_run"
  --iteration 322 --iterations 100 --evaluate-every 20
  --az "$engine" --gen ./chushogi-gen --out "$out"
)
if [[ "${1:-}" == --check ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi
exec "${command[@]}"
