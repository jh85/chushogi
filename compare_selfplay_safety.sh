#!/usr/bin/env bash
# Matched 20-iteration baseline vs sampling/target safety, then 400 games.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CHUSHOGI_EVAL_POLICY=legal
make chushogi-az chushogi-gen
exec "$PYTHON" az/safety_experiment.py \
  --source az/data/hybrid_64600_to84600/main --iteration 422 --iterations 20 \
  --az ./chushogi-az --gen ./chushogi-gen \
  --pairs 200 --out az/data/royal_safety_experiment_84600 --launch
