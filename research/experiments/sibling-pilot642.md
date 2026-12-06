# 256-position labeling pilot with AlphaZero iteration 642

The pilot measures whether a short AlphaZero search can distinguish plausible moves well enough to train the learned correction in the material-prior NNUE. The observations are differences in expected points between moves from the same position and how often their ordering changes with search budget. The unit of sampling is a game. Keep all positions and children from each game together for subsequent fitting or uncertainty estimates.

## Frozen positions and labels

We generated 128 complete handcrafted self-play games with seeds 1134200–1134327. Each starts with ten random legal plies, then uses depth 2 and quiescence depth 1. The referee uses lishogi rules, fourfold repetition and a 1,000-ply cap. Generation produced 35,196 plies and 4,898 eligible snapshots in 41.39 seconds. Every game was replayed before selection. [Source trajectories](../results/sibling-pilot642/trajectories.json.gz) · [Configuration and SHA-256 hashes](../results/sibling-pilot642/config.json)

The fixed sample comprises 86 roots at plies 10–99, 85 at 100–249, 73 at 250–499, and 12 at ply 500 or later. It covers 127 games. Roots have distinct effective signed NNUE inputs. The driver screens the roots and their legal successor boards against the previous move-choice audit, the distillation test positions, scored match openings and referee fixtures. [Frozen roots](../results/sibling-pilot642/roots/config.json)

Each root contributes three different successor boards. We take the incumbent material-prior NNUE choice at depth 3 and the teacher choice at 64 simulations, merging moves that produce the same board. We fill the remaining slots from the eight highest-prior remaining moves, seeking a different capture count or promotion flag when available. The choices therefore emphasize plausible alternatives and tactical variety. Their frequencies depend on this selection policy.

Each live child gets an independent 64- and 256-simulation search with full game history, batch one, seed 642, no root noise, and the frozen teacher's tactical settings. The recorded target is expected points for the original mover, computed as `1 − child root_score`. The driver also saves the raw win/draw/loss probabilities, root visits and proof flags. Referee endings and immediate winning replies take precedence. Terminal children receive exact scores at both budgets and require no search. The incumbent uses QDepth 2, PVS off and FastQLeaf off.

## Results and decision

All 256 roots and 768 children were labeled. At 256 simulations, 436 of the 768 sibling pairs were within one percentage point of expected score. The median spread from best to worst of three choices was 2.41 percentage points in early play, 1.37 in middle play and 0.76 in late play. These figures include exact outcomes. [All labels](../results/sibling-pilot642/labels.json.gz) · [Phase summary](../results/sibling-pilot642/summary.json)

For the training decision, we kept pairs where both children had full-budget searches at both settings. We excluded referee endings, immediate winning replies, teacher-reported mate and the teacher's `all_root_moves_lost` flag at either budget. That left 659 children and 627 sibling pairs. We grouped pairs using only the 64-simulation gap, then checked whether the 256-simulation teacher preferred the same move. The one-percentage-point threshold comes from the earlier audit. Intervals are descriptive 95% percentile intervals from 10,000 bootstrap draws of whole source games, retaining all pairs from each sampled game.

| Gap at 64 simulations | Pairs | Same preference at 256 | Reversals | Ties | Agreement and interval |
|---|---:|---:|---:|---:|---:|
| At least one percentage point | 292 | 274 | 18 | 0 | 93.8% (90.3–96.8%) |
| Under one percentage point | 335 | 257 | 77 | 1 | 76.7% (71.4–81.8%) |

Above the threshold, 129/135 early, 87/93 middle and 58/64 late pairs retained their ordering. The late subset came from only 19 games. Even when both moves were non-captures without promotion, 119/128 retained their ordering. The two searches used the same teacher and seed, so the percentages measure budget stability on these selected moves. [Counts, filters, hashes and intervals](../results/sibling-pilot642/scale-check.json)

Of the 274 pairs above the threshold with stable ordering, the incumbent static NNUE agreed on 124, preferred the other move on 142 and tied 8. We verified the exported integer scores against the recorded C++ scores for all 659 eligible children. We then held channel zero fixed and allowed each child's learned correction the full ±142.1875 cp available before integer conversion. Of the 150 missed or tied preferences, 68 are impossible to order as the teacher does under that cap, even allowing the most favorable correction for each child. The other 82 come from 59 roots in 52 games. They pass this necessary condition. A single set of weights would still have to fit and generalize. Alpha-beta search can also resolve tactics beyond the static evaluator. [Reproducible analysis](../diagnostics/sibling_scale642.py)

**Decision.** Try 2,048 fresh development roots, three children each and both budgets, with the existing 16-unit architecture. The pilot labeling took 14 minutes 50 seconds on four cores. At that rate labeling would take about two hours, plus roughly six minutes for comparable source-game generation. Retain representation from all phases and sample late roots across more independent games. Split by whole games before fitting, keep siblings together and screen for duplicate effective NNUE inputs across splits. Reserve the 256-root pilot for development.

Compare a value-only fit and a value-plus-ranking fit on identical children, with the same frozen material term and correction cap. Give close or budget-disputed pairs less ranking weight and keep proof-flagged and referee labels separate. On held-out games compare both exports to the incumbent on ordinary move ordering and searched-value error. Use the 64-simulation gap to define the main ordering subset and include budget reversals when scoring against the 256-simulation teacher. An improvement there warrants a fresh paired 250 ms match against the incumbent with both searches configured identically. Measured playing strength will determine whether to adopt the candidate.

## Reproduce and inspect

The pilot ran on November 24, 2026 on an AMD Ryzen 9 9955HX. Each of the four CPU-only teacher workers used one physical core (4–7) at nice level 15. The first 18 finished roots across the four workers passed a separate referee replay of all 54 moves and checks of the 108 saved scores.

From the chushogi checkout, inspect the final summary and reproduce the training-set analysis.

```sh
python3 research/experiments/sibling_pilot642.py --status
OPENBLAS_NUM_THREADS=1 /tmp/chu-research-env/bin/python research/diagnostics/sibling_scale642.py
```

Per-root results are saved atomically to `research/runs/sibling-pilot642/labels`. On completion the driver publishes `labels.json.gz` and `summary.json` under `research/results/sibling-pilot642`.

These commands reproduce or resume the run. The first regenerates missing complete source games. The second verifies the frozen inputs and skips completed roots. The driver takes an exclusive lock for the duration of the run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/tmp/chu-research-env/bin/python
nice -n 15 taskset -c 4-7 "$PY" research/experiments/searched_trajectories.py \
  research/runs/sibling-pilot642/trajectories --games 128 --seed 1134200 --workers 4
nice -n 15 taskset -c 4-7 "$PY" -u research/experiments/sibling_pilot642.py \
  --checkpoint /home/ei/Downloads/iter_0642.pt
```

[Pilot driver](sibling_pilot642.py) · [Earlier 24-pair audit and training proposal](sibling-labels642.md)
