#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py=${CHU_PYTHON:-/tmp/chu-research-env/bin/python}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run=research/runs/disagreement-rollouts642
out=research/results/disagreement-rollouts642
mkdir -p "$run"
exec 9>"$run/pipeline.lock"
flock -x 9
flock -s "$run/data.lock" true
if [[ ! -s "$out/labels.json.gz" ]]; then
    taskset -c 4-15 "$py" -u research/experiments/disagreement_rollouts642.py
fi
flock -s "$run/fit-match.lock" true
if [[ ! -s "$out/match-summary.json" ]]; then
    taskset -c 4-15 "$py" -u research/experiments/disagreement_rollouts_fit642.py
fi
taskset -c 3 "$py" research/diagnostics/check_disagreement_rollouts642.py
