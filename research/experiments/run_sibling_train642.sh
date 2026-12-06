#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
run=research/runs/sibling-train642
mkdir -p "$run"
exec 9>"$run/pipeline.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${CHU_PYTHON:-/tmp/chu-research-env/bin/python}"
trap 'echo "Pipeline stopped at shell line $LINENO" >&2' ERR
"$py" -u research/experiments/searched_trajectories.py "$run/trajectories" --games 1024 --seed 1144200 --workers 4
"$py" -u research/experiments/sibling_train642.py
"$py" -u research/experiments/sibling_fit642.py
"$py" -u research/experiments/sibling_match642.py
