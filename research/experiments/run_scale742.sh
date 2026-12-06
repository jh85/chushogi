#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${CHU_TRAIN_PYTHON:-/tmp/chu-research-env/bin/python}
run=research/runs/scale742
out=research/results/scale742
mkdir -p "$run"
case "${1:-start}" in
  start)
    if [[ ! -f "$out/data-complete.json" ]] && ! tmux has-session -t '=chu-data742' 2>/dev/null; then
      tmux new-session -d -s chu-data742 -c "$PWD" bash research/experiments/run_scale742.sh data
    fi
    if [[ ! -f "$out/complete.json" ]] && ! tmux has-session -t '=chu-fit742' 2>/dev/null; then
      tmux new-session -d -s chu-fit742 -c "$PWD" bash research/experiments/run_scale742.sh chain
    fi
    ;;
  status)
    python3 - <<'PYSTATUS'
import json
from pathlib import Path
out=Path("research/results/scale742")
run=Path("research/runs/scale742")
p=out/"progress.json"
if p.exists():
    print("Audited usable children",json.loads(p.read_text())["ordinary"])
print("Label receipts written",sum(1 for _ in run.glob("shard-*/labels/*.json")))
for arm in ("warm","small","full"):
    for log in sorted(run.glob(f"fit-{arm}-*.log")):
        lines=log.read_text().splitlines()
        if lines:
            print(lines[-1])
for contest in ("corpus","duration"):
    n=sum(1 for _ in (run/"matches"/contest).glob("pairs/*/game-*.json"))
    print(contest,"games",n,"/ 144")
print("Final verification complete",(out/"complete.json").exists())
PYSTATUS
    ;;
  data)
    exec "$py" -u research/experiments/scale742_data.py >> "$run/data.log" 2>&1
    ;;
  chain)
    exec >> "$run/pipeline.log" 2>&1
    for arm in warm small full; do
      until [[ -f "$out/$arm/config.json" ]]; do
        if ! tmux has-session -t '=chu-data742' 2>/dev/null; then
          echo "Label producer stopped before sealing $arm. See $run/data.log."
          exit 1
        fi
        sleep 10
      done
      "$py" -u research/experiments/scale742_fit.py "$arm"
    done
    "$py" -u research/experiments/scale742_fit.py grade
    "$py" -u research/experiments/scale742_match.py
    ;;
  *) exit 2 ;;
esac
