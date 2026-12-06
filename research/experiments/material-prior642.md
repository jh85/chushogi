# Move choice and material in the iteration 642 student

The distilled 16-unit student had a 10.2% score against the handcrafted evaluator at 250 ms/move despite predicting the teacher’s raw expected score within 4.31 percentage points on its held-out data. Both players used the same alpha-beta search. We ran an offline move-choice audit and a small fixed-depth playing experiment while the tournament client used its existing export. The development jobs ran sequentially on logical CPU 14 at nice level 15 with a single thread and no GPU. [Equal-time match](teacher-match642.md)

## Move-choice audit

Generate 12 new complete handcrafted self-play games from ten random legal opening plies (seeds 1064200–1064211). Both sides use depth 2 and quiescence depth 1 for generation. Sample the positions one eighth, half and seven eighths of the way through the post-opening part of each game. The fractions account for differences in game length, which ranged from 108 to 1,000 plies. Use the same 36 roots and legal moves for both players. This is development material.

At each root, each alpha-beta player chooses with depth 3, quiescence depth 2 and full game history. Iteration 642 AlphaZero searches the root, then searches each **distinct chosen child independently** with 64 simulations, batch one, no root noise, a fixed seed, fourfold repetition and tactical probes. The child’s searched score is already expected points for the opponent. The original mover receives `1 − child_score`. The referee checks board endings, fourfold repetition and the 1,000-ply limit. It also checks every legal reply to each selected move for a one-ply win. For static move rankings, use the midrank among all legal moves, scoring terminal outcomes first. Each position contributes once to each evaluator’s averages. [Specification, hashes and full trajectories](../results/move-ranking642/config.json) · [Corrected scores and phase breakdown](../results/move-ranking642/expected-points-v2.json)

| Measure across 36 positions | NNUE | Handcrafted |
|---|---:|---:|
| Depth-3 choice matched the teacher’s move | 10 | 4 |
| Median static rank of the teacher’s move (1 is best) | 15.5 | 26.5 |
| Mean teacher estimate for the chosen move | 51.09% | 50.66% |
| Chosen moves allowing an immediate win | 0 | 0 |
| Net material loss of at least one pawn after the teacher’s reply | 7 | 10 |

The original archived JSON files halved the nonterminal teacher estimates a second time. The corrected scores above use the same moves and search visits.

The two players chose the same move on 12 roots. NNUE’s move earned the higher teacher estimate on 12, the handcrafted move on 11, and 13 were equal. A two-ply material loss can include a sound sacrifice. The teacher’s short-search estimates on these handcrafted trajectories gave little separation, despite the large head-to-head difference. Imitating more teacher moves on this sample was an unreliable guide to playing strength.

## Candidate and playing protocol

We kept the student’s 15 clipped hidden units, quartered their output weights with integer rounding, and used its wide linear unit to score the engine’s material and advancement terms. Its feature rows account for promoted roles, royals and dead last-rank pawns/lances. An output weight of 655 converts each two-centipawn linear accumulator unit to approximately 1.999 cp. The nonlinear contribution is bounded by 142.19 cp before final rounding. This candidate requires no retraining or engine change. Its linear feature totals reproduced the handcrafted evaluation on 287 existing fixtures and all 36 audit roots before applying the output scale. The exported model also ran through the Python/C++ parity and make/undo checks. [Candidate network](../results/material-prior642/candidate.nnue) · [Frozen configuration](../results/material-prior642/config.json)

Before game play, fix 12 new ten-ply openings (seeds 1074200–1074211), both colors and both opponents. Use the stronger handcrafted evaluator as the primary screening opponent and the original 642 student as a second opponent. Every game uses the same depth-2 alpha-beta search, quiescence depth 2, one thread and PVS off. Use the lishogi referee, fourfold repetition, and the 1,000-ply draw cap, with board results first. Report individual two-sided 95% Hoeffding intervals on opening-pair scores. This design screens for a large effect at a fixed horizon. Elapsed-time playing strength requires another match.

| Opponent at depth 2 | Candidate wins | Draws | Candidate losses | Score | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Handcrafted | 13 | 3 | 8 | 60.4% | 21.2%–99.6% |
| Original 642 student | 24 | 0 | 0 | 100.0% | 60.8%–100% |

The candidate improved on the original student at this horizon. Its score against the handcrafted player was higher on four opening pairs, level on seven, and lower on one. The interval includes 50%. All 48 games reached a referee result and passed replay. [Summaries](../results/material-prior642/summary.json) · [Games](../results/material-prior642/games.json.gz)

After the depth-2 comparison, we fixed a separate short-clock sample against the handcrafted player. Use 16 new ten-ply openings, seeds 1084200–1084215, and play both sides at 24 ms/move plus a common 10 ms scheduling allowance. Use the same rules, draw limits, hardware allocation and quiescence settings. Count time forfeits and report all 32 games.

The candidate won 17, drew 2 and lost 13 at 24 ms per move. Its 56.3% score had a paired 95% interval of 22.3%–90.2%. Both players reached median depth 2, both used a median of 24.03 ms, and neither forfeited. All 32 games replayed to their recorded first terminal ply. The 12 audit, 12 fixed-depth, and 16 short-clock opening boards were mutually distinct and screened against the 480 distillation openings and 32 teacher-match openings. [Timed summary](../results/material-prior642/summary-24.json) · [Timed games and configuration](../results/material-prior642/games-24.json.gz)

Restoring a material baseline improved on the distilled student at depth 2. The two comparisons with handcrafted evaluation leave the benefit of the neural correction unresolved. Before entering the candidate in a tournament, test that correction against the handcrafted player at a longer equal clock on a quiet machine. Keep the export frozen and use fresh paired openings. The direct experiment against AlphaZero still applies to the original student.

The 250 ms follow-up uses the frozen candidate and 240 new opening pairs. [Protocol and progress command](material-prior250.md)

## Reproduce

From the chushogi checkout, these commands use independent development files and resume a completed game or audit trajectory.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/tmp/chu-research-env/bin/python
TRAJ=research/runs/move-ranking642/trajectories
nice -n 15 taskset -c 14 "$PY" research/experiments/searched_trajectories.py "$TRAJ" --games 12 --seed 1064200 --workers 1
nice -n 15 taskset -c 14 "$PY" research/diagnostics/move_ranking.py "$TRAJ" /home/ei/Downloads/iter_0642.pt research/runs/move-ranking642/points-v2
nice -n 15 taskset -c 14 "$PY" research/experiments/material_prior642.py
nice -n 15 taskset -c 14 "$PY" research/match.py research/runs/material-prior642/timed24 \
  --a research/results/material-prior642/candidate.nnue --b handcrafted --all-openings \
  --pairs 16 --seed 1084200 --opening 10 --cpu 14 --ms 24 --grace 10 --qdepth 2
```
