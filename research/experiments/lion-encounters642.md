# Does targeted training help the NNUE handle a defended royal?

This experiment tests the signed 16-unit NNUE, with and without 11 lion-distance rows, on legal decisions where a lion approaches an opposing royal and the defender has a concrete reply. The models in the [previous experiment](lion-royal642.md) saw relatively few close encounters. Here we compare both of those architectures before and after augmenting their training games. The primary endpoint is the difference between the two augmented fits in static ordering of ordinary sibling moves on fresh naturally occurring encounters. Secondary diagnostics include two plies of search, choices that permit an immediate loss, transfer to the earlier broad validation set and a separate two-royal test.

## How the positions were collected

We generated 1,024 complete lishogi games from new ten-ply uniform legal openings, seeds 1314200–1315223. Both players used the existing depth-2 handcrafted engine with QDepth 1. Games ended by board result, fourfold repetition or 1,000 plies. Generation took 129.79 s with 12 workers on an AMD Ryzen 9 9955HX. Replaying all 293,526 plies produced 1,321 nonterminal moves in 543 games where a native lion or promoted kirin moved closer to the nearest opposing royal, finished within two king steps and left the set of defending royals intact. The unit is a played approach. One game can contain multiple approaches. [Generator](searched_trajectories.py) · [Sampling protocol](../results/lion-encounters642/config.json)

For a position to qualify, the defender had to have a legal reply that captured the approaching lion or moved an approached royal beyond two king steps of **every** enemy lion. We required a continuing board after the reply and enumerated all legal countermoves to exclude replies that immediately lost the game. A longer forced win can still exist. This yielded 1,011 approaches in 475 games. Every approach in the natural sample was against a single royal. [Scanner](../diagnostics/lion_encounters.cpp) · [Corpus counts](../results/lion-encounters642/selection.json)

To study a surviving second royal, we generated an additional 256 independently seeded ten-ply openings. A deterministic continuation policy favored legal elephant promotion, preserved royals and lions, and then encouraged an enemy lion to approach. Of these, 252 reached a qualifying position within 120 plies. These are reachable, deliberately constructed scenarios. Their frequency and difficulty do not estimate tournament play. The held-out set contains 17 approaches to a prince while the king survives and 15 to a king while the prince survives. The rule, capture and immediate-loss tests are identical in both sources. [Frozen positions, moves, alternatives and defense witnesses](../results/lion-encounters642/plan.json.gz)

| Source | Additional training roots | Held-out roots |
|---|---:|---:|
| Natural games, one defending royal | 96 | 64 |
| Guided legal continuations, two defending royals | 32 | 32 |

Each root comes from a distinct game or opening. Within each cell half are attacker decisions immediately before the approach, and half are defender decisions immediately after. Opening seeds were partitioned before nomination using seed 1334200. Selected positions and siblings were checked for input collisions across games, against old label archives, reserved opening suites and the iteration-642 distillation corpus. A second pass using the stock command-line referee replayed every selected history and all 716 listed defensive moves, including every legal countermove. Of the witnesses, 434 captured the lion and 282 evacuated a royal. Targeted fixtures also check an apparently legal recapture that exposes the last king, a lion capture-and-return, and a royal escape. [Independent referee audit](../results/lion-encounters642/defense-audit.json)

## Labels and model comparison

For the attacker we include the played approach, a move that leaves the tracked lion in place, and a withdrawal if available. The fallback is a same-distance lion move, another approach, a royal capture or another hold. For the defender we include a verified defense, the other kind of verified defense when available, and another legal option. The frozen material-prior evaluator orders moves within each class. Terminal outcomes take precedence. Each root has three distinct successor boards, frozen before labeling. The alternatives represent a sampled decision rather than every possible move.

Iteration-642 AlphaZero evaluates each live child at 64 and 256 simulations, with the full move history, CPU inference, one thread and a fixed search seed. Values are expected points for the player who chose the move. Board and history outcomes and verified immediate losses have separate tags. As in the original training recipe, only ordinary searches enter fitting. For ordinary move ordering, require a gap of at least one expected-score percentage point at 64 simulations and a distinct 256-simulation preference. Student ties receive half credit. [Labels](../results/lion-encounters642/labels.json.gz) · [Teacher settings and hashes](../results/lion-encounters642/config.json)

We compare four sets of weights. The old control and distance exports were frozen before this study. For both new arms we append the 128 training roots once to the original 1,638 roots. We hold architecture width, material initialization, residual cap, objective and the 16-epoch optimizer schedule fixed, using the same three seeds as before. Appending data increases the number of optimizer steps per epoch. Both new arms get the same training budget. The 96 targeted held-out roots and the original 410-root broad validation split supply no fitting examples. The reported contrasts average over the three fits. Percentile intervals use 10,000 resamples of complete source games, seed 1344200, conditional on these fits. Only natural static ordinary ordering was designated primary. The secondary endpoints and subgroups have descriptive intervals. [Fit and scoring code](lion_encounters_fit642.py) · [Model manifest](../results/lion-encounters642/models/config.json)

## Results

On the primary natural holdout, the augmented distance model agreed with the teacher on 76.54% of eligible move pairs, versus 73.15% for the augmented control. The +3.40 percentage point difference had a paired 95% interval of 0.00 to +8.16 points. There were 54 eligible pairs from 26 of the 64 held-out games. Before adding the training examples, the distance model already led its control by 3.70 points. The data augmentation changed the distance model's static ordering by +0.93 points (interval 0.00 to +2.42) and the control's by +1.23 points (−1.72 to +5.80). [Complete metrics, denominators and intervals](../results/lion-encounters642/results.json)

| Agreement with the 256-simulation teacher | Eligible pairs | Old control | Old distance | Augmented control | Augmented distance |
|---|---:|---:|---:|---:|---:|
| Natural encounters, static | 54 | 71.91% | 75.62% | 73.15% | 76.54% |
| Natural encounters, two child plies | 54 | 85.19% | 85.19% | 85.19% | 85.19% |
| Guided two-royal encounters, static | 85 | 78.82% | 77.65% | 77.25% | 78.43% |
| Guided two-royal encounters, two child plies | 85 | 86.27% | 86.27% | 88.04% | 87.65% |
| Previous broad validation, static | 463 | 47.19% | 47.62% | 47.73% | 49.28% |

Search starts from each sampled child with its full move history, depth 2, QDepth 2 and PVS off. On the natural holdout the two augmented models both picked a teacher-best move among the three alternatives 92.19% of the time after search, including exact outcomes and ties. For the guided two-royal sample, the distance effect on ordinary ordering was +1.18 points before search (interval −3.49 to +5.95) and −0.39 after search (−1.20 to 0.00). On the broad development validation set, augmented distance improved static ordering over augmented control by 1.55 points (+0.18 to +3.09). Its absolute value error was 6.31 expected-score points, compared with 6.22 for the old distance model. [Per-position predictions for all 12 exports](../results/lion-encounters642/predictions.json.gz)

**Why the defensive ranking sample is small.** The referee identified 135 of the 672 sampled moves as permitting an immediate winning reply. The 256-simulation teacher flagged another 42 as proven mates and one child was terminal. The existing ordinary-search training objective excludes these cases. Of 54 eligible natural test pairs, 51 came from attacking decisions and only three from defense. We also measured the choice among all three moves where at least one option permits an immediate loss and at least one sibling has ordinary searched values. All four configurations chose the immediate loss on seven of 18 natural positions using static values, and on zero of 18 after search. Of the 17 defensive decisions in that subset, the numbers were six and zero. On the 16 guided attacking positions, the teacher uniquely preferred approaching five times, holding five times, withdrawing five times and moving the lion at the same distance once. A short distance on its own does not determine the best move. [Label provenance and counts](../results/lion-encounters642/label-summary.json)

The six augmented exports passed the existing perft, search, make/undo and incremental checks and agreed with the independent integer reference on all 9,108 held-out child/model scores. Labeling took 281.21 seconds elapsed across 12 CPU workers. Fitting and exporting the six networks took 5.05 seconds combined on one core, excluding verification and the search diagnostics. An independent tally reproduced the primary ordering effect and interval from the archived labels and predictions.

Keep the current playing baseline. The new data provides a tactical comparison at two child plies. The gain in static ordering did not carry through to a gain at this search depth on natural encounters. No games were played between these augmented exports. The next dataset should require two distinct defensive continuations that both survive an immediate reply, then label which one holds up under deeper search. This targets the part of defense that this sample measured on just three ordinary pairs.

## Reproduce

Run from the chushogi checkout with the frozen iteration-642 checkpoint at the path in the labeling driver and the archived inputs from the previous distance experiment. These commands use the existing CPU Python environment. Generation resumes by game, labeling by root, and fitting by verified export. The labeling driver supports `--prepare` and `--status`. The published plan includes the full history to every decision, so the defense audit can be repeated directly.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/tmp/chu-research-env/bin/python
run=research/runs/lion-encounters642
nice -n 10 taskset -c 4-15 "$py" -u research/experiments/searched_trajectories.py "$run/trajectories" --games 1024 --seed 1314200 --workers 12
g++ -std=c++17 -O2 -Wall -Wextra -Isrc research/diagnostics/lion_encounters.cpp src/{types,position,sfen,usi,movegen,status}.cpp -o "$run/lion-encounters"
nice -n 10 taskset -c 4-15 "$py" -u research/experiments/lion_encounters642.py
nice -n 10 taskset -c 2 "$py" research/diagnostics/check_lion_encounters642.py
nice -n 10 taskset -c 4 "$py" -u research/experiments/lion_encounters_fit642.py
```
