# Trained AlphaZero comparison, iteration 542

Scores and win–draw–loss counts are from the alpha-beta player’s perspective. Each row covers all 32 prespecified opening pairs. Both colors of every opening were played at each control. Games used one CPU core per board and no GPU. Each clock had 40 ms of common allowance. Intervals are individual 95% paired Hoeffding intervals. The same opening seeds recur across rows.

| Evaluator | Time/move | W–D–L | Score | 95% interval | Clock losses, AB / AZ |
|---|---:|---:|---:|---:|---:|
| NNUE | 250 ms | 22–26–16 | 54.7% | 30.7%–78.7% | 0 / 0 |
| NNUE | 1000 ms | 19–17–28 | 43.0% | 19.0%–67.0% | 0 / 0 |
| Handcrafted | 250 ms | 20–11–33 | 39.8% | 15.8%–63.9% | 0 / 0 |
| Handcrafted | 1000 ms | 26–7–31 | 46.1% | 22.1%–70.1% | 0 / 1 |

NNUE led at 250 ms. AlphaZero led at 1000 ms. Both paired intervals include 50%, leaving the strength ordering unresolved.

## Search and adjudication

| Evaluator | Time/move | Mean plies | Median AB nodes | Median AB depth | Median AZ visits | Median AB / AZ decision (ms) | Total decision-hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| NNUE | 250 ms | 695.6 | 183792 | 3 | 15 | 250.1 / 259.8 | 3.09 |
| NNUE | 1000 ms | 662.8 | 734134 | 4 | 62 | 1000.1 / 1008.0 | 11.56 |
| Handcrafted | 250 ms | 523.4 | 204198 | 4 | 15 | 250.1 / 258.9 | 2.30 |
| Handcrafted | 1000 ms | 505.4 | 740821 | 4 | 62 | 1000.1 / 1008.3 | 8.72 |

- **nnue-250.** 11 bareking, 22 moveLimit, 4 repetition, 27 royalslost. 64 games finished within the clock, scoring 54.7% for alpha-beta. The capped boards had a median of 16.5 pieces. 2 of 22 had a side with multiple royals. [Game records](nnue-250.json.gz)
- **nnue-1000.** 6 bareking, 13 moveLimit, 4 repetition, 41 royalslost. 64 games finished within the clock, scoring 43.0% for alpha-beta. The capped boards had a median of 12 pieces. 0 of 13 had a side with multiple royals. [Game records](nnue-1000.json.gz)
- **handcrafted-250.** 12 bareking, 1 draw, 8 moveLimit, 2 repetition, 41 royalslost. 64 games finished within the clock, scoring 39.8% for alpha-beta. The capped boards had a median of 7.5 pieces. 1 of 8 had a side with multiple royals. [Game records](handcrafted-250.json.gz)
- **handcrafted-1000.** 10 bareking, 3 moveLimit, 4 repetition, 46 royalslost, 1 time. 63 games finished within the clock, scoring 45.2% for alpha-beta. The capped boards had a median of 4 pieces. 0 of 3 had a side with multiple royals. [Game records](handcrafted-1000.json.gz)

## Evaluator differences against the shared opponent

Within each opening pair, compare the two-game NNUE score against AZ to the two-game handcrafted score against AZ. These are descriptive common-opponent contrasts. The earlier direct evaluator matches are reported in the [experiment log](../../EXPERIMENTS.md).

- At 250 ms, the NNUE score difference was +14.8 percentage points. It scored higher on 20 opening pairs, equally on 4, and lower on 8.
- At 1000 ms, the NNUE score difference was -3.1 percentage points. It scored higher on 9 opening pairs, equally on 10, and lower on 13.

Scores conditional on finishing within the clock are descriptive. Time forfeits count in the primary result. Search nodes and MCTS visits count different operations. The match uses CPU FP32 inference at batch one. Decision-hours sum completed go-to-bestmove intervals across boards. Setup, referee time, and any timed-out decisions are excluded. Relative strength on GPU hardware, under different clocks, or with different network training data requires a separate experiment.

The full moves, per-decision diagnostics, and per-block configuration manifests are in the compressed archives alongside this report. Every game was replayed by the referee and every opening independently regenerated from its assigned seed. The separate calibration games are excluded. See [the frozen protocol](../../experiments/iter0542.md).

## Cost of a higher-precision replication

A fresh fixed sample of 185 independent opening pairs (370 games) per control gives a 95% Hoeffding half-width of at most ten percentage points under the same assumptions. Use new opening seeds and freeze the players and adjudication before play. The estimates below scale the observed decision time for NNUE against iteration 542 to that sample size.

- 250 ms per move requires an estimated 18 decision-hours.
- 1000 ms per move requires an estimated 67 decision-hours.
