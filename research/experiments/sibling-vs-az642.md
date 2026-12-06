# Value-plus-ranking NNUE versus AlphaZero 642 at one second

The 16-unit value-plus-ranking NNUE scored 57.1% against the prior material-based NNUE at 250 ms. The prior NNUE scored 25.0% against AlphaZero 642 on 32 opening pairs at one second. This run tests the selected export directly against the frozen CPU AlphaZero player. The primary question is which player scores above 50% under this clock. The earlier 25.0% score provides historical context across different sets of openings. [NNUE selection and match](../results/sibling-train642/match/REPORT.md) · [Previous AlphaZero comparison](material-prior642-vs-az642.md)

## Fixed protocol

Play 192 games, reversing colors on 96 opening pairs. The first pair uses the standard initial position. The remaining 95 use ten seeded legal plies (seeds 1184201–1184295). All 95 were screened by effective NNUE input against the earlier scored openings, iteration-642 distillation corpus, sibling-training and validation positions, sibling pilot, and referee fixtures. Full move histories and both model hashes were fixed before the first game. [Frozen configuration and openings](../results/sibling-train642-vs-az642/config.json)

Both players receive 1,000 ms per move plus the same 40 ms scheduling allowance. One game runs per physical Ryzen 9 9955HX core on CPUs 4–15. On each lane the players take turns sharing one core. AlphaZero uses a private warmed single-threaded CPU FP32 inference server, batch one, no GPU, and a one-million simulation ceiling. Its root mate budget is 5,000 nodes, probe depth 3, probe budget 2,000 nodes, opening sampling disabled and seed tied to the opening. Alpha-beta uses QDepth 2, advancement 2, PVS off and FastQLeaf off. The runner, binaries, referee and inference code were copied from the previous scored one-second match and verified by hash. The new evaluator is the export chosen on the 2,048-position experiment.

Use lishogi rules with referee board results first, a draw on fourfold repetition and a 1,000-ply draw limit. Time forfeits and resignations count. An NNUE win scores one point and a draw half a point. Complete the fixed sample without early stopping. The primary two-sided 95% Hoeffding interval uses the 96 opening-pair means, giving a half-width of 13.9 percentage points before clipping. All 192 games must replay to their recorded outcome before publication. The previous one-second run used 10.29 combined decision-hours for 64 games. At that rate the new run would use about 31 core-hours, or 2 hours 35 minutes with perfectly balanced lanes, plus game setup and variation in game lengths.

## Run, resume and inspect

From the chushogi checkout, these commands display progress and resume an interrupted run. The production session is named `chu-sibling-vs-az642`. A file lock prevents a second driver from using the same run directory, and the runner writes every completed game atomically.

```sh
python3 research/experiments/sibling_vs_az642.py --status
nice -n 10 taskset -c 4-15 /tmp/chu-research-env/bin/python -u research/experiments/sibling_vs_az642.py
```

The log is at `research/runs/sibling-train642-vs-az642/driver.log`. After referee replay, the driver publishes `games.json.gz`, `summary.json` and `REPORT.md` in `research/results/sibling-train642-vs-az642/`. The summary includes decision time and time losses for both players, alpha-beta depth, and MCTS root visits. [Match driver](sibling_vs_az642.py)
