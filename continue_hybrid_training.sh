#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CHUSHOGI_EVAL_POLICY=legal
exec "$PYTHON" az/continue_training.py \
  --source az/data/optimizer_experiment/branches/muon_adamw \
  --iteration 222 --iterations 100 --evaluate-every 20 \
  --az az/data/optimizer_experiment/branches/bin/chushogi-az \
  --gen ./chushogi-gen --out az/data/hybrid_44600_to64600
