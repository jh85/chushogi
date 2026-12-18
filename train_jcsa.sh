#!/usr/bin/env bash
# From-scratch AlphaZero self-play training under JCSA chu shogi rules.
#
# Quick start right after `git clone https://github.com/jh85/chushogi.git`:
#   ./train_jcsa.sh --arch transformer
#   ./train_jcsa.sh --arch resnet
#   ./train_jcsa.sh --arch fc
#
# Inspect configuration and parameter count without launching:
#   ./train_jcsa.sh --arch resnet --check
#
# Resume an interrupted run:
#   ./train_jcsa.sh --arch resnet --resume
#
# Compare all three trained models head-to-head under JCSA rules:
#   python3 az/checkpoint_tournament.py --rules jcsa --proof-aware --royal-filter \
#     --checkpoints az/data/jcsa_transformer/ckpt/best.pt \
#                   az/data/jcsa_resnet/ckpt/best.pt \
#                   az/data/jcsa_fc/ckpt/best.pt \
#     --pairs 50 --sims 256 --workers 8 --out az/data/jcsa_arch_comparison
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
  cat <<'EOF'
Usage: ./train_jcsa.sh [transformer|resnet|fc] [OPTIONS]

Train a from-scratch AlphaZero chu shogi agent under JCSA rules with periodic
regression-gating tournaments.

Model & Run Options:
  --arch ARCH              transformer | resnet | fc (default: transformer)
  --epochs N               Self-play/training epochs (default: 100)
  --run-dir DIR            Output directory (default: az/data/jcsa_<arch>)
  --resume                 Resume an existing run directory
  --seed N                 Base RNG seed (default: 20260001)

Training Options:
  --optimizer OPT          muon_adamw | adamw (default: muon_adamw)
  --value-target TARGET    blend | z | a0gb | softz (default: blend)
  --lam FLOAT              Search-Q share for blend target (default: 0.5)
  --train-steps N          Optimizer updates per epoch (default: 200)
  --train-batch N          Training minibatch size (default: 256)
  --max-positions N        Replay buffer window (default: 1000000)
  --lr FLOAT               Peak/stable learning rate (default: 0.001)
  --lr-schedule SCHED      cosine | wsd (default: cosine)
  --min-lr FLOAT           Floor learning rate after decay (default: 0.0001)
  --decay-start-step N     WSD only: global step to begin cooldown; 0=stable forever (default: 0)
  --lr-decay-steps N       Cosine horizon or WSD cooldown length in steps (default: epochs * train-steps)
  --muon-lr-scale FLOAT    Muon LR multiplier (default: 1.0)
  --muon-warmup-steps N    Muon warmup steps (default: 50)

Self-Play & Hardware Options:
  --workers N              Self-play worker processes (default: auto from CPU cores)
  --games N                Games per worker per epoch (default: auto, >=32 games/epoch)
  --eval-servers N         GPU eval server processes (default: auto from workers)
  --sims N                 MCTS simulations per move (default: 256)
  --batch N                MCTS leaf eval batch size (default: 16)
  --temp-plies N           Sampling plies; -1 = full game (default: -1)
  --root-policy-temp F     Root policy temperature (default: 1.25)
  --mate-nodes N           Root mate solver node budget (default: 5000)
  --probe-depth N          In-tree shallow mate probe depth (default: 3)
  --probe-nodes N          In-tree shallow mate probe budget (default: 2000)
  --no-safety              Disable --safe-sampling and --safe-policy

Tournament & Regression Gate Options:
  --tournament-every N     Run checkpoint tournament every N epochs, 0=off (default: 10)
  --tournament-pairs N     Color-paired openings per matchup (default: 20)
  --tournament-sims N      Simulations per move in tournaments (default: same as --sims)
  --tournament-workers N   Parallel workers in tournaments (default: same as --workers)
  --promote-threshold F    Promote candidate to best.pt if score >= F (default: 0.50)
  --rollback-threshold F   Roll back current.pt to best.pt if score < F (default: 0.45)
  --no-regression-gate     Run tournaments without automatic rollback

Environment & Utility:
  --python PATH            Python interpreter with torch + numpy (default: auto)
  --check, --dry-run       Build binaries if needed, verify model & print command, then exit
  -h, --help               Show this help message
EOF
}

ARCH="transformer"
EPOCHS=100
RUN_DIR=""
RESUME=0
SEED=20260001

OPTIMIZER="muon_adamw"
VALUE_TARGET="blend"
LAM="0.5"
TRAIN_STEPS=200
TRAIN_BATCH=256
MAX_POSITIONS=1000000
LR="0.001"
LR_SCHEDULE="cosine"
MIN_LR="0.0001"
DECAY_START_STEP=0
LR_DECAY_STEPS=""
MUON_LR_SCALE="1.0"
MUON_WARMUP_STEPS=50

WORKERS=""
GAMES=""
EVAL_SERVERS=""
SIMS=256
BATCH=16
TEMP_PLIES=-1
ROOT_POLICY_TEMP="1.25"
MATE_NODES=5000
PROBE_DEPTH=3
PROBE_NODES=2000
SAFETY=1

TOURNAMENT_EVERY=10
TOURNAMENT_PAIRS=20
TOURNAMENT_SIMS=""
TOURNAMENT_WORKERS=""
PROMOTE_THRESHOLD="0.50"
ROLLBACK_THRESHOLD="0.45"
REGRESSION_GATE=1

PYTHON_BIN="${PYTHON:-}"
CHECK_ONLY=0

if [[ $# -gt 0 && "$1" != -* ]]; then
  ARCH="$1"
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) ARCH="$2"; shift 2 ;;
    --epochs|--iterations) EPOCHS="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --seed) SEED="$2"; shift 2 ;;
    --optimizer) OPTIMIZER="$2"; shift 2 ;;
    --value-target) VALUE_TARGET="$2"; shift 2 ;;
    --lam) LAM="$2"; shift 2 ;;
    --train-steps) TRAIN_STEPS="$2"; shift 2 ;;
    --train-batch) TRAIN_BATCH="$2"; shift 2 ;;
    --max-positions) MAX_POSITIONS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --lr-schedule) LR_SCHEDULE="$2"; shift 2 ;;
    --min-lr) MIN_LR="$2"; shift 2 ;;
    --decay-start-step) DECAY_START_STEP="$2"; shift 2 ;;
    --lr-decay-steps) LR_DECAY_STEPS="$2"; shift 2 ;;
    --muon-lr-scale) MUON_LR_SCALE="$2"; shift 2 ;;
    --muon-warmup-steps) MUON_WARMUP_STEPS="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --games) GAMES="$2"; shift 2 ;;
    --eval-servers) EVAL_SERVERS="$2"; shift 2 ;;
    --sims) SIMS="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --temp-plies) TEMP_PLIES="$2"; shift 2 ;;
    --root-policy-temp) ROOT_POLICY_TEMP="$2"; shift 2 ;;
    --mate-nodes) MATE_NODES="$2"; shift 2 ;;
    --probe-nodes) PROBE_NODES="$2"; shift 2 ;;
    --probe-depth) PROBE_DEPTH="$2"; shift 2 ;;
    --no-safety) SAFETY=0; shift ;;
    --tournament-every) TOURNAMENT_EVERY="$2"; shift 2 ;;
    --tournament-pairs) TOURNAMENT_PAIRS="$2"; shift 2 ;;
    --tournament-sims) TOURNAMENT_SIMS="$2"; shift 2 ;;
    --tournament-workers) TOURNAMENT_WORKERS="$2"; shift 2 ;;
    --promote-threshold) PROMOTE_THRESHOLD="$2"; shift 2 ;;
    --rollback-threshold) ROLLBACK_THRESHOLD="$2"; shift 2 ;;
    --no-regression-gate) REGRESSION_GATE=0; shift ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --check|--dry-run) CHECK_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$ARCH" in
  transformer|resnet|fc) ;;
  *) echo "Error: --arch must be one of: transformer, resnet, fc (got: $ARCH)" >&2; exit 2 ;;
esac
case "$LR_SCHEDULE" in
  cosine|wsd) ;;
  *) echo "Error: --lr-schedule must be cosine or wsd (got: $LR_SCHEDULE)" >&2; exit 2 ;;
esac

# Auto-detect a Python interpreter with torch and numpy installed.
find_python() {
  local cand
  for cand in \
    "${PYTHON_BIN}" \
    "${VIRTUAL_ENV:+${VIRTUAL_ENV}/bin/python}" \
    "./.venv/bin/python" \
    "./venv/bin/python" \
    "$HOME/venv/bin/python" \
    "$(command -v python3 || true)"; do
    [[ -n "$cand" && -x "$cand" ]] || continue
    if "$cand" -c "import torch, numpy" >/dev/null 2>&1; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

if [[ -n "$PYTHON_BIN" ]]; then
  if ! "$PYTHON_BIN" -c "import torch, numpy" >/dev/null 2>&1; then
    echo "Error: Python interpreter '$PYTHON_BIN' cannot import torch and numpy." >&2
    exit 1
  fi
else
  if ! PYTHON_BIN="$(find_python)"; then
    echo "Error: could not find a Python interpreter with PyTorch and NumPy." >&2
    echo "Install them (e.g. pip install torch numpy) or pass --python /path/to/python." >&2
    exit 1
  fi
fi

# Auto-detect sensible hardware defaults when not explicitly overridden.
NPROC="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
if [[ -z "$WORKERS" ]]; then
  if (( NPROC >= 48 )); then
    WORKERS=44
  elif (( NPROC > 2 )); then
    WORKERS=$(( NPROC - 2 ))
  else
    WORKERS=1
  fi
fi
if [[ -z "$GAMES" ]]; then
  if (( WORKERS >= 16 )); then
    GAMES=2
  else
    GAMES=$(( (32 + WORKERS - 1) / WORKERS ))
  fi
fi
if [[ -z "$EVAL_SERVERS" ]]; then
  if (( WORKERS >= 32 )); then
    EVAL_SERVERS=4
  elif (( WORKERS >= 16 )); then
    EVAL_SERVERS=2
  else
    EVAL_SERVERS=1
  fi
fi
[[ -n "$RUN_DIR" ]] || RUN_DIR="az/data/jcsa_${ARCH}"
if [[ -z "$LR_DECAY_STEPS" ]]; then
  if [[ "$LR_SCHEDULE" == "wsd" && "$DECAY_START_STEP" -eq 0 ]]; then
    LR_DECAY_STEPS=0
  else
    LR_DECAY_STEPS=$(( EPOCHS * TRAIN_STEPS ))
  fi
fi
[[ -n "$TOURNAMENT_SIMS" ]] || TOURNAMENT_SIMS="$SIMS"
[[ -n "$TOURNAMENT_WORKERS" ]] || TOURNAMENT_WORKERS="$WORKERS"

# Build C++ engines automatically if missing or out of date.
make -s chushogi-gen chushogi-az

# Verify model construction and print parameter count & device info.
"$PYTHON_BIN" - "$ARCH" <<'PY'
import sys, torch
sys.path.insert(0, "az")
import model as M
arch = sys.argv[1]
net = M.build_model(arch)
total = M.count_parameters(net)
trunk = sum(p.numel() for n, p in net.named_parameters() if n.startswith("trunk."))
dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"[jcsa] model={arch} params={total:,} (trunk={trunk:,}) config={net.model_config}")
print(f"[jcsa] device={dev} torch={torch.__version__}")
PY

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CHUSHOGI_EVAL_POLICY=legal

cmd=(
  "$PYTHON_BIN" az/run_loop.py
  --run-dir "$RUN_DIR"
  --az ./chushogi-az
  --gen ./chushogi-gen
  --python "$PYTHON_BIN"
  --arch "$ARCH"
  --rules jcsa
  --iterations "$EPOCHS"
  --workers "$WORKERS"
  --games "$GAMES"
  --eval-servers "$EVAL_SERVERS"
  --dynamic-games
  --eval-max-batch 128
  --eval-batch-wait-ms 1
  --eval-tcp-nodelay
  --sims "$SIMS"
  --batch "$BATCH"
  --temp-plies "$TEMP_PLIES"
  --root-policy-temp "$ROOT_POLICY_TEMP"
  --train-steps "$TRAIN_STEPS"
  --train-batch "$TRAIN_BATCH"
  --max-positions "$MAX_POSITIONS"
  --value-target "$VALUE_TARGET"
  --lam "$LAM"
  --optimizer "$OPTIMIZER"
  --muon-lr-scale "$MUON_LR_SCALE"
  --muon-warmup-steps "$MUON_WARMUP_STEPS"
  --lr "$LR"
  --lr-schedule "$LR_SCHEDULE"
  --min-lr "$MIN_LR"
  --decay-start-step "$DECAY_START_STEP"
  --lr-decay-steps "$LR_DECAY_STEPS"
  --mate-nodes "$MATE_NODES"
  --probe-depth "$PROBE_DEPTH"
  --probe-nodes "$PROBE_NODES"
  --strength-every "$TOURNAMENT_EVERY"
  --strength-pairs "$TOURNAMENT_PAIRS"
  --strength-sims "$TOURNAMENT_SIMS"
  --strength-workers "$TOURNAMENT_WORKERS"
  --strength-proof-aware
  --strength-royal-filter
  --seed "$SEED"
  --stop-file "$RUN_DIR/STOP"
)

if (( SAFETY )); then
  cmd+=( --safe-sampling --safe-policy )
fi
if (( REGRESSION_GATE && TOURNAMENT_EVERY > 0 )); then
  cmd+=( --regression-gate
         --promote-threshold "$PROMOTE_THRESHOLD"
         --rollback-threshold "$ROLLBACK_THRESHOLD" )
fi
if (( RESUME )); then
  cmd+=( --resume )
fi

if [[ "$LR_SCHEDULE" == "wsd" ]]; then
  if (( DECAY_START_STEP > 0 )); then
    LR_DESC="wsd(cooldown step ${DECAY_START_STEP}->+$LR_DECAY_STEPS, ${LR}->${MIN_LR})"
  else
    LR_DESC="wsd(warmup->stable ${LR})"
  fi
else
  LR_DESC="cosine(${LR}->${MIN_LR} over ${LR_DECAY_STEPS} steps)"
fi
echo "[jcsa] rules=jcsa optimizer=${OPTIMIZER} lr=${LR_DESC} value_target=${VALUE_TARGET} epochs=${EPOCHS} games/epoch=$((WORKERS * GAMES)) sims=${SIMS}"
if (( TOURNAMENT_EVERY > 0 )); then
  echo "[jcsa] tournaments: every ${TOURNAMENT_EVERY} epochs (${TOURNAMENT_PAIRS} pairs @ ${TOURNAMENT_SIMS} sims, gate=${REGRESSION_GATE}, promote>=${PROMOTE_THRESHOLD}, rollback<${ROLLBACK_THRESHOLD})"
fi
echo "[jcsa] run_dir=${RUN_DIR} (create ${RUN_DIR}/STOP to stop cleanly after the current epoch)"

if (( CHECK_ONLY )); then
  printf '[jcsa] command: '
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

exec "${cmd[@]}"
