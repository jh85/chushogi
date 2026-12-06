# Frozen material-prior NNUE versus AlphaZero iteration 642

The material-prior candidate scored 54.5% against handcrafted alpha-beta at 250 ms per move. The earlier student that played AlphaZero used a different evaluator. This experiment compares the new candidate directly with the full policy-and-value MCTS player. [Handcrafted comparison](../results/material-prior642-250/REPORT.md) · [Earlier teacher match](teacher-match642.md)

## Results

AlphaZero posted the higher score at both clocks. The candidate earned 46 of 128 points at 250 ms and 16 of 64 at one second. Under the prespecified paired Hoeffding analysis, the primary 250 ms interval includes 50%, leaving the strength ordering unresolved at that control. The one-second interval lies below 50%, supporting an AlphaZero advantage at that clock on this CPU.

| Time per move | Candidate wins | Draws | AlphaZero wins | Candidate score | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| 250 ms (primary) | 30 | 32 | 66 | 35.9% | 19.0%–52.9% |
| 1,000 ms | 10 | 12 | 42 | 25.0% | 1.0%–49.0% |

At 250 ms the candidate took more points on 6 opening pairs, split 29 and took fewer on 29. Its wins included 21 last-royal captures, eight bare-king wins and one AlphaZero time forfeit. There were 28 draws at the 1,000-ply cap and four by repetition. Median decision times were 250.1 ms for the candidate and 259.7 ms for AlphaZero. [250 ms summary](../results/material-prior642-vs-az642/summary-250.json) · [250 ms games](../results/material-prior642-vs-az642/games-250.json.gz)

At one second the candidate took more points on one opening pair, split 10 and took fewer on 21. All 52 decisive games ended on the board. Eleven draws reached the cap and one repeated. Median decision times were 1,000.1 ms for the candidate and 1,009.2 ms for AlphaZero. The candidate reached median depth 4 at both clocks, and AlphaZero’s median root visits rose from 13 to 55. [One-second summary](../results/material-prior642-vs-az642/summary-1000.json) · [One-second games](../results/material-prior642-vs-az642/games-1000.json.gz)

An independent tally reproduced the summaries and intervals from the saved game records. All 192 games passed another replay through the frozen referee. The earlier unmodified student scored 1.6% and 6.3% respectively against the same AlphaZero checkpoint. The new candidate’s higher scores are encouraging, though the two experiments used different opening suites.

## Fixed design

At the primary 250 ms clock, play both colors of 64 openings. Pair zero starts from the initial position. The other 63 boards follow ten seeded legal plies and were checked against the distillation corpus openings, teacher and width comparisons, move-ranking audit and material-prior matches. At one second, play both colors of the first 32 openings. Report the clocks separately because they share boards. This makes 128 games at 250 ms and 64 at one second. Freeze both models throughout. [Model and executable hashes, full openings and settings](../results/material-prior642-vs-az642/config.json)

Use the lishogi referee with board endings first, fourfold repetition and a 1,000-ply draw cap. Each game uses one physical Ryzen 9 9955HX CPU core, one thread per player, a private warmed batch-one FP32 AlphaZero inference server and zero GPUs. Apply the same 40 ms clock allowance to each player and count time forfeits. Alpha-beta uses quiescence depth 2, advancement 2 and PVS off. MCTS gets the full clock with its existing tactical probes and deterministic move selection.

Score draws as half a point. For each clock, average within opening pairs and use the two-sided 95% paired Hoeffding interval from the existing match runner. Finish both fixed samples. An interval entirely above or below 50% supports the corresponding player at that clock. The respective half-widths before truncation are 17.0 and 24.0 percentage points. A close result will need a higher-precision match on fresh openings.

## Run or resume

The scored run uses twelve low-priority workers pinned to physical cores 4–15 on this machine. Each worker owns complete opening pairs and a private inference server. All workers finish the 250 ms control before the one-second control starts. A detached tmux session named `material-prior642-vs-az642` manages both controls. From the chushogi checkout, use the first command below to check progress and the second to resume an interrupted parallel run. Each finished game is saved atomically.

```sh
python3 research/experiments/material_prior_vs_az642.py --status
nice -n 10 /tmp/chu-research-env/bin/python -u research/experiments/material_prior_vs_az642.py
```

The driver verifies the frozen files and openings, records the actual allocation, and writes `research/runs/material-prior642-vs-az642/driver.log`. After each control it compares all recorded openings to the manifest, replays the games with the frozen referee, and publishes `summary-<ms>.json` and `games-<ms>.json.gz` beside the match manifest.

### Serial reproduction

These commands run the complete sample serially from the chushogi checkout. With game lengths similar to the earlier teacher match, the two clocks together would use about 11 single-core decision-hours. Running independent pairs on separate physical cores can reduce elapsed time.

```sh
(
  set -e
  export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  for ms in 250 1000; do
    pairs=64
    if [ "$ms" = 1000 ]; then pairs=32; fi
    nice -n 10 /tmp/chu-research-env/bin/python research/match.py \
      "research/runs/material-prior642-vs-az642-serial/$ms" \
      --a research/results/material-prior642/candidate.nnue --b az \
      --checkpoint /home/ei/Downloads/iter_0642.pt --pairs "$pairs" --seed 1104200 \
      --opening 10 --cpu 14 --ms "$ms" --grace 40 --qdepth 2 \
      --az-sims 1000000 --az-batch 1 --az-mate-nodes 5000 --az-probe-depth 3 --az-probe-nodes 2000
  done
)
```

The preflight verified the candidate and checkpoint hashes and the earlier teacher match's engine, referee and inference code hashes. After warm-up, each engine returned a referee-legal opening move within the deadline at both clocks. These four individual decisions were excluded from match scoring.
