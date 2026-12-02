#!/usr/bin/env bash
# Fresh 200 paired openings / 400 games; checkpoints and engines stay fixed.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHUSHOGI_EVAL_POLICY=legal
exec "$PYTHON" az/safety_confirmation.py \
  --source az/data/royal_safety_experiment_84600 \
  --out az/data/royal_safety_experiment_84600/confirmation_seed202611500 \
  --seed 202611500 --pairs 200 --launch
