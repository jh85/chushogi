# Does a longer move budget improve the relative score of the wider NNUE?

The primary comparison is the 1,024-channel player's change in score between 250 and 1,000 ms per move. Secondary clocks are 2,000, 4,000 and 8,000 ms. They run in increasing order, one complete match at a time, independent of interim outcomes. Each clock has the same fixed 72 opening pairs, 144 games. The comparisons at secondary clocks are exploratory. A positive change and a score above 50% answer different questions.

Use the replay-verified 250 ms value-plus-ranking match as the historical control. Reuse its two graded native binaries, six epoch-32 exports, lishogi referee, options, 40 ms scheduling grace, one thread per player and physical-core scheduler. The only playing option changed is movetime. Both widths trained with teacher 642 on the same data. No retraining, tuning, new checkpoint, resignation threshold or adjudication is introduced. All games count, including time forfeits, fourfold repetition and the 1,000-ply cap. Each opening is ten plies from the initial position.

Within each of the three matched training seeds and two first-game colors, shuffle the historical opening indices using Python Random(1724200) in seed then color order. Select the first 12 of each group independently of historical game scores, interleave the six groups and preserve first-game order. Record each source index. Reuse those exact assignments at every clock. All 72 openings count equally. Score a win as 1 and a draw as 0.5.

Estimate the wide player's score and percentage-point change relative to 250 ms. Average the two colors within an opening. For each clock contrast, take 50,000 bootstrap replicates using NumPy default_rng(1734200), sampling 12 whole openings with replacement within each of the six strata. Preserve both clocks and both sides of every sampled opening. Report two-sided percentile 95% intervals. The intervals are pointwise and conditional on these six exports. The short-clock games were played earlier on the same host. Report nodes, depth and forfeits alongside score. No outcome-based stopping or sample expansion.

Run from the chushogi repository root with the original joint-width-match642 snapshot and verified results present. The default command freezes all clock manifests before the first game and resumes from atomic game receipts. It replays each completed clock before advancing.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /tmp/chu-research-env/bin/python -u research/experiments/joint_width_clock642.py
/tmp/chu-research-env/bin/python research/experiments/joint_width_clock642.py --status
```
