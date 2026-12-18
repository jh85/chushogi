# JCSA From-Scratch AlphaZero Training Guide

This guide documents the three parameter-matched AlphaZero architectures (`transformer`, `resnet`, `fc`), the training methodology carried over and adapted from the Lishogi runs, and how to run 100-epoch or 200+ epoch from-scratch JCSA self-play training with regression-gating tournaments.

---

## 1. Three Parameter-Matched Models (`az/model.py`)

All three backbones share the exact same `(B, 82, 12, 12)` input planes and factored per-square policy (`50,688` logits) + WDL value (`3` logits) heads so comparisons isolate the backbone inductive bias with **<0.35% parameter difference**:

| Architecture | Class | Default Config | Total Params | Trunk Params | Delta vs Transformer |
|---|---|---|---:|---:|---:|
| `transformer` | `ChuNet` (original) | `d_model=256, blocks=6, heads=8` | **5,198,795** | 4,735,488 (91.1%) | baseline |
| `resnet` | `ChuResNet` (pre-act 2D SE-ResNet) | `channels=192, blocks=7, se_channels=16` | **5,216,635** | 4,694,704 (90.0%) | +0.34% |
| `fc` | `ChuFCNet` (all-FC / MLP-Mixer) | `d_model=256, blocks=7, token_dim=512, channel_dim=1024` | **5,182,651** | 4,719,344 (91.1%) | -0.31% |

- **`ChuFCNet`** uses purely `nn.Linear` layers (cross-square spatial mixing over the 144 squares + per-square channel mixing, with no attention and no convolutions), avoiding the `11,808 × 50,688` flat-layer bottleneck while keeping >91% of parameters in the trunk.
- **Automatic checkpoint architecture detection**: Checkpoints save `model_config`, and `az/eval_server.py` / `az/checkpoint_tournament.py` automatically detect each checkpoint's architecture (while remaining backward-compatible with legacy `ChuNet` checkpoints). This lets you run head-to-head tournaments directly across Transformer, ResNet, and FC checkpoints.

---

## 2. Training Method: Lishogi History & JCSA From-Scratch Recommendations

### What the Lishogi agents used
- **Optimizer**: Started from scratch with **AdamW**, then switched at step 40,600 after a controlled A/B experiment (`compare_optimizers.sh`) to **hybrid Muon + AdamW** (`--optimizer muon_adamw`, `lr=1e-3`, `wd=0.01`, `muon_lr_scale=1.0`, `muon_warmup_steps=50`, `adjust_lr_fn='match_rms_adamw'`, cosine decay to `1e-4`, grad clip `1.0`). Hybrid Muon + AdamW scored **58.25%** (222W–22D–156L over 400 games) against AdamW and remained the production optimizer through step 188,600.
- **Value target**: Started from scratch with `z` (game outcomes), then switched to `a0gb` (greedy-path leaf target) at step 40,600 once the value head was already trained.
- **Self-play & safety**: Full-game visit sampling (`--temp-plies -1 --root-policy-temp 1.25`), mate probes (`--mate-nodes 5000 --probe-depth 3 --probe-nodes 2000`), and royal safety (`--safe-sampling --safe-policy`), evaluated with `--proof-aware --royal-filter`.

### Recommendations used for from-scratch JCSA training
1. **Keep hybrid Muon + AdamW (`muon_adamw`) across all three models**:
   - Transformer (`ChuNet`) and FC (`ChuFCNet`) use native `torch.optim.Muon` on all 2D `trunk.*` weights and `AdamW` on embeddings, positional parameters, norms, biases, and heads.
   - Because PyTorch's native `torch.optim.Muon` only accepts 2D tensors, `az/optimizers.py` adds `ConvAwareMuon` for `ChuResNet`, which matches native `torch.optim.Muon` on 2D tensors and applies standard Muon 2D-flattened `(C_out, C_in * kH * kW)` Newton-Schulz orthogonalization to 4D `Conv2d` kernels.
2. **Use `--value-target blend --lam 0.5` from scratch (instead of pure `a0gb`)**:
   - In `src/az/mcts.cpp`, `a0gb` bootstraps from the searched leaf's neural value. At step 0 with random weights, non-terminal leaves output ~0.5, which makes value learning very slow early on.
   - `blend` (`0.5 * z + 0.5 * rootQ`) anchors immediately to true game outcomes `z`, preserves explicit draw probability in the 3-way WDL target, and reduces variance with search `rootQ`. (You can still pass `--value-target z` or `--value-target a0gb` if desired.)
3. **Full JCSA rule support end-to-end**:
   - `chushogi-az` supports `--rules jcsa` on `selfplay` (recording `"rules": "jcsa"` in game JSON records) and `rules jcsa` in the CLI for `go az` / matches.
   - `az/run_loop.py`, `az/eval_match.py`, and `az/checkpoint_tournament.py` propagate `--rules jcsa` to all players and referees.

---

## 3. Quick Start: Training Under JCSA Rules (`train_jcsa.sh`)

Right after cloning the repository:

```bash
git clone https://github.com/jh85/chushogi.git
cd chushogi
```

`train_jcsa.sh` automatically builds `chushogi-gen` and `chushogi-az` via `make`, detects a Python interpreter with PyTorch and NumPy, and chooses sensible worker and eval-server counts for your CPU cores.

### Dry-run / inspect configuration and parameter count

```bash
./train_jcsa.sh --arch transformer --check
./train_jcsa.sh --arch resnet --check
./train_jcsa.sh --arch fc --check
```

### Start 100-epoch from-scratch training

```bash
./train_jcsa.sh --arch transformer
./train_jcsa.sh --arch resnet
./train_jcsa.sh --arch fc
```

All three runs use the same default seed (`20260001`), optimizer (`muon_adamw`), value target (`blend`, `lam=0.5`), simulation budget (`256`), and training steps per epoch (`200`), saving outputs under:
- `az/data/jcsa_transformer/`
- `az/data/jcsa_resnet/`
- `az/data/jcsa_fc/`

To stop a run cleanly after the current epoch finishes, create its stop file:

```bash
touch az/data/jcsa_resnet/STOP
```

To resume an interrupted run:

```bash
./train_jcsa.sh --arch resnet --resume
```

---

## 4. Training for 200 Epochs (or Extending Beyond 100)

### Starting a fresh 200-epoch run

Pass `--epochs 200`:

```bash
./train_jcsa.sh --arch transformer --epochs 200
./train_jcsa.sh --arch resnet --epochs 200
./train_jcsa.sh --arch fc --epochs 200
```

Everything scales automatically:
- `--lr-decay-steps` automatically becomes `200 × 200 = 40,000` steps (full cosine decay from `1e-3` to `1e-4` over all 200 epochs).
- Tournaments run every 10 epochs by default (20 tournaments total). To run fewer tournaments on a 200-epoch run, add `--tournament-every 20`.

### Extending a completed 100-epoch run to 200 epochs

Because `--epochs` (forwarded to `--iterations` in `az/run_loop.py`) counts **additional** epochs when resuming, run:

```bash
./train_jcsa.sh --arch resnet --resume --epochs 100
```

**Learning-rate note**:
- By default, a 100-epoch run decays the learning rate to the `1e-4` floor by step 20,000, so resuming for another 100 epochs continues training at a constant `1e-4` (effective for fine-tuning).
- If you already know you may extend a run from 100 to 200+ epochs later, pass `--lr-decay-steps 40000` (or `200000`, matching the Lishogi runs) on the initial launch and pass the same `--lr-decay-steps` when resuming.

### Open-ended training with WSD (Warmup–Stable–Decay)

When you don't know the total number of epochs in advance, use `--lr-schedule wsd`:

1. **Warmup + Stable phase** (ramps `0 → lr` over the first 1,000 steps / 5 epochs, then stays constant indefinitely across any number of `--resume` runs):
   ```bash
   ./train_jcsa.sh --arch transformer --lr-schedule wsd --lr 5e-4 --epochs 500
   # Extend indefinitely later:
   ./train_jcsa.sh --arch transformer --lr-schedule wsd --lr 5e-4 --resume --epochs 500
   ```
2. **Branch-off Decay (cooldown)** whenever you want a peak annealed checkpoint (e.g., after epoch 1,000 / step `200,000`, hardlinking existing replay with `cp -al` so it uses almost no extra disk space):
   ```bash
   cp -al az/data/jcsa_transformer az/data/jcsa_transformer_cd1000
   ./train_jcsa.sh --arch transformer --run-dir az/data/jcsa_transformer_cd1000 \
     --resume --lr-schedule wsd --lr 5e-4 --min-lr 5e-5 \
     --decay-start-step 200000 --epochs 100
   ```
   This smoothly decays `5e-4 → 5e-5` over the 100 cooldown epochs (`20,000` steps) while leaving `az/data/jcsa_transformer/` untouched in its Stable phase for future continuation.

---

## 5. Regression-Gating Tournaments

Enabled by default in `train_jcsa.sh` (via `--regression-gate` in `az/run_loop.py`):

- Every `--tournament-every 10` epochs, plays a paired-opening JCSA tournament (`--tournament-pairs 20` = 40 games/matchup, `--proof-aware --royal-filter`, matching mate probe budgets) comparing the new candidate checkpoint against `ckpt/best.pt` and `ckpt/anchor.pt`:
  - **Score ≥ 0.50** (`--promote-threshold`): promotes the candidate to `ckpt/best.pt`.
  - **0.45 ≤ Score < 0.50**: keeps `ckpt/best.pt` unchanged and continues training from `ckpt/current.pt` (avoids false rollbacks from small-sample noise).
  - **Score < 0.45** (`--rollback-threshold`): logs a regression and atomically rolls `ckpt/current.pt` back to `ckpt/best.pt` so eval servers immediately reload the last confirmed checkpoint.
- Every tournament decision is recorded in `<run_dir>/tournament_history.json`.

---

## 6. Head-to-Head Architecture Comparison Tournament

Once all three models have trained for the same number of epochs, compare their best checkpoints head-to-head under JCSA rules in a single tournament:

```bash
python3 az/checkpoint_tournament.py \
  --rules jcsa --proof-aware --royal-filter \
  --checkpoints az/data/jcsa_transformer/ckpt/best.pt \
                az/data/jcsa_resnet/ckpt/best.pt \
                az/data/jcsa_fc/ckpt/best.pt \
  --pairs 50 --sims 256 --workers 8 \
  --out az/data/jcsa_arch_comparison
```

Each eval server spawned by `checkpoint_tournament.py` automatically detects its checkpoint's architecture (`transformer`, `resnet`, or `fc`), and results are written to `az/data/jcsa_arch_comparison/summary.json`.
