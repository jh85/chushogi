#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
exec "$PYTHON" az/diversification_experiment.py \
  --source az/data/safety_88600_to108600/main --iteration 542 \
  --out az/data/diversified_starts_108600 --iterations 20 \
  --bank-size 2048 --candidate-limit 6144 --pairs 200 --launch "$@"
