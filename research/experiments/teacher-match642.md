# Can the 16-unit student beat its AlphaZero teacher?

The contestants are the complete playing engines. The signed 16-unit NNUE was trained on 50,000 fitting positions using iteration 642's raw value head. In this match the student chooses moves by alpha-beta and the teacher chooses moves by MCTS using its policy and value heads. Both weights are frozen. [Student selection and teacher provenance](distill642.md)

## Fixed design

The primary comparison uses 32 opening pairs at 250 ms/move. The secondary comparison uses the first 16 pairs at 1,000 ms/move. Each suite includes the starting board and seeded ten-ply legal openings, with opposite colors on each board. The driver checks the new opening boards against the 480 corpus openings, the 16 width-selection openings, and the previous iteration 542 teacher-match openings. The machine-readable manifest records the actual openings before play. The same boards recur across controls, and each control is reported separately. [Frozen configuration and opening suite](../results/teacher-match642/config.json)

One board and its two engines share a physical core of the Ryzen 9 9955HX. Up to 16 games run concurrently on separate physical cores. Each board has a private CPU FP32 inference server, one PyTorch thread, batch one and no cross-game batching. All 16 cores share package power and caches, and concurrency falls as boards finish. The OS has about 90 GiB of physical RAM, with no per-engine memory limit. There is no GPU allocation. Hashes in the manifest identify the referee, engines and both models.

The student uses QDepth 2, PVS off, Advance 2 and one search thread. AlphaZero uses timed MCTS, a maximum of one million simulations, MateNodes 5000, ProbeDepth 3 and ProbeNodes 2000. Move sampling and the perpetual-check guard are off, as in the earlier teacher comparison. Warm up each inference server before timed decisions. Each engine receives the same elapsed-time budget and 40 ms of scheduling allowance. A missed deadline forfeits the game. There is no score-based resignation or material adjudication. The lishogi referee applies board results before the fourfold repetition and 1,000-ply draw rules.

Score a win as 1, a draw as 0.5 and a loss as 0 for the student. Average the two scores for each opening before computing uncertainty. Use an individual two-sided 95% paired Hoeffding interval at each control. An interval wholly above 50% supports a student advantage at that clock, and one wholly below supports the teacher. An interval crossing 50% leaves the ordering unresolved. Finish the fixed sample regardless of intermediate results. At these sample sizes the untruncated half-widths are 24.0 and 34.0 percentage points respectively. These first matches can identify a large gap. A narrower gap requires a higher-precision study with a prespecified sample on additional independent openings.

## Run or resume

From the chushogi checkout with the matching binaries and CPU PyTorch environment:

```sh
env MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /tmp/chu-research-env/bin/python -u research/experiments/teacher_match642.py /home/ei/Downloads/iter_0642.pt
```

The driver verifies the model hashes, snapshots both weights, persists each game, and regenerates the opening suite. Before accepting a result it replays every game through the referee, including the first terminal ply or a recorded clock forfeit. The archives retain moves and per-decision search diagnostics. Completed moves can be replayed exactly. New elapsed-time searches can choose different moves.

## Handcrafted evaluator control

After inspecting the 250 ms teacher result, we specified a separate 32-pair match to isolate the evaluator. Compare the same 16-unit export directly with the material-and-advancement evaluator in the same alpha-beta binary, at 250 ms per move. Fix all 32 boards, reversed sides, hardware, common clock allowance, quiescence and termination settings to those of the primary teacher match. Use the same paired interval and complete the sample before interpreting it. A new run uses the opening manifest above and checks the referee and engine hashes against the teacher experiment.

```sh
python3 research/experiments/handcrafted_match642.py
```

The student won 6 games, drew 1 and lost 57. Its score was 10.2%, with a paired 95% interval of 0.0%–34.2%. There were 56 last-royal losses, seven bare-king endings and one draw at the move limit. Neither engine forfeited, and all 64 games passed referee replay. The NNUE and handcrafted players both reached median depth 3, with median node counts of 146,482 and 155,931 respectively. The run used 1.37 hours of completed decisions across boards. The handcrafted evaluator was stronger under the same search implementation and clock. These games do not establish how handcrafted search ranks against the iteration 642 AlphaZero player. [Configuration](../results/handcrafted-match642/config.json) · [Summary](../results/handcrafted-match642/summary.json) · [Game archive](../results/handcrafted-match642/games.json.gz)

## Direct match results

All scores below award one point for a student win and half a point for a draw. Each interval uses the opening pair as its sampling unit.

| Time per move | NNUE wins | Draws | AlphaZero wins | NNUE score | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| 250 ms (primary) | 0 | 2 | 62 | 1.6% | 0.0%–25.6% |
| 1,000 ms | 0 | 4 | 28 | 6.3% | 0.0%–40.2% |

At 250 ms, AlphaZero won 59 games by taking the last royal and three by the bare-king rule. One game repeated and one reached the 1,000-ply limit. All 64 games passed referee replay and neither engine forfeited. The student reached median depth 4 and visited a median of 155,658 alpha-beta nodes per decision. The teacher made a median of 12 MCTS root visits per decision. Median elapsed times were 250.1 and 259.3 ms respectively, within the common 290 ms deadline. Completed decisions summed to 1.83 hours across all boards. [Game archive](../results/teacher-match642/games-250.json.gz) · [Summary](../results/teacher-match642/summary-250.json)

At one second, all 28 wins ended with the loss of the student's last royal, and four games drew by repetition. All 32 games passed referee replay and neither engine forfeited. The student reached median depth 4 with 653,625 nodes, and the teacher made a median of 50 root visits. Median elapsed times were 1,000.1 and 1,009.1 ms. Completed decisions summed to 3.47 hours. In a sample taken under full load during the primary match, peak resident sizes reported up to that instant were 294 MiB for an AZ inference server, 6.9 MiB for an AZ client, 8.9 MiB for a student and 4.0 MiB for a referee. [Game archive](../results/teacher-match642/games-1000.json.gz) · [Summary](../results/teacher-match642/summary-1000.json) · [Memory and affinity snapshot](../results/teacher-match642/resource-snapshot.json)

Both rule-specific, equal-clock comparisons support the same conclusion. Full iteration 642 AlphaZero was stronger than the frozen 16-unit distilled alpha-beta player on this CPU. The teacher won from the initial position with either color at both clocks. The 4.31-percentage-point prediction error on held-out positions measures agreement with the teacher's raw value; move selection also depends on distinguishing legal alternatives and the search that uses those values. This experiment tests the deployed systems together. Other NNUE features, supervision, search methods, and GPU allocations require their own comparisons. [Distillation and training costs](distill642.md)

The next diagnostic is move ranking. On fresh positions from complete games, score the same legal moves with the student and the handcrafted evaluator and compare their ordering with deeper teacher search. Report separately how often each evaluator prefers a move that gives up material or the last royal, and split the results by game phase. This tests whether the student's low average value error hides mistakes that change actual decisions, before incurring another training run.
