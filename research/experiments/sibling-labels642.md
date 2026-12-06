# Training the correction to the material evaluation

The strongest tested NNUE freezes material and advancement in one accumulator. It retains 15 units from an iteration-642 value-distillation model, with their output weights divided by four and rounded. Those weights were fitted before the material term was installed. The exported correction is bounded by 142.19 centipawns. This player scored 54.5% against handcrafted alpha-beta at 250 ms, and 25.0% against the full AlphaZero teacher at one second. A new fit can preserve the material term and train the correction in the context where search uses it. [Construction](material-prior642.md) · [Handcrafted match](../results/material-prior642-250/REPORT.md) · [AlphaZero match](material-prior642-vs-az642.md)

## Development measurements

The earlier move-choice audit sampled 36 positions from 12 handcrafted self-play games. The original distilled student and handcrafted engine chose different moves at 24 of these positions. We reanalysed both children of every disagreement with AlphaZero iteration 642, at 64 and 256 simulations, restoring the complete move history. Both budgets use batch one, seed 642, the same tactical probes, lishogi rules and fourfold repetition. The teacher backs up win probability plus half the draw probability. The original audit halved the scores again when switching sides. A fresh run using `1 − child_score` reproduced all 48 corrected 64-simulation scores within one millionth of an expected point. Forty-six of the 48 children used both full budgets. The two remaining children had zero root visits and scored zero for the mover at both budgets. [Archived positions and move selection](material-prior642.md) · [Configuration, labels, visits and timings](../results/sibling-labels642-points-v2.json)

| Across the 24 move pairs | 64 simulations | 256 simulations |
|---|---:|---:|
| Median absolute difference in the teacher's expected score | 0.52 percentage points | 0.63 percentage points |
| Pairs within one percentage point | 15 | 14 |
| Mean search seconds per child, one core | 0.96 | 3.79 |

The teacher preferred the same move in 21 pairs, reversed its preference in two, and tied one pair at both budgets. At 256 simulations the gaps for the reversals were both below 0.08 percentage points. This is agreement between search budgets of the same teacher. These 24 selected disagreements from 12 games give limited information about other positions or the true values of these moves.

As a separate check, we compared the current candidate with a copy of the same export with its last 15 output weights zeroed. For all 3,396 legal nonterminal children of the 36 roots, we computed the difference between the two integer C++ scores from the original mover's perspective. The within-position spread of that correction had a median of 38.5 centipawns, ranging from 0 to 101. This measures how much the learned term can distinguish choices in these games. [Per-position spans](../results/sibling-labels642-points-v2.json)

## Training pilot

The 256-root pilot launched with the corrected scale. [Sampling, commands and progress](sibling-pilot642.md)

1. Select 256 roots from fresh development trajectories, covering early, middle and late play. Give each root three distinct legal choices where possible, including the incumbent's move, a teacher choice and an alternative with a different tactical or positional consequence. Keep the final match openings and tactical evaluation material separate. The 64/256-simulation comparison above remains development evidence.
2. Score each child from the root mover's perspective using its full history. Record referee outcomes, proven results, search visits and expected points separately. Compare the two budgets to measure separation and label stability by phase. At the rates above, 768 children at both budgets would take roughly 15 minutes of search on four physical cores plus game generation, initialization and bookkeeping. The larger sample could cost more if positions differ.
3. If there is enough signal, expand the corpus. Fit the 15 learned units with material and advancement fixed; keep the same features, 16-unit width, correction bound and export format. Calibrate the mapping from engine score to expected points on training games. Compare a model fitted to searched values with an otherwise identical one that also learns the within-position ordering. Use soft preferences or lower weights for close calls. Both fits should see exactly the same children. The Stockfish training documentation also describes mapping evaluation scores into expected outcomes. [Stockfish NNUE documentation](https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html)
4. Split by complete games, keep sibling moves together, and screen for duplicate effective NNUE inputs across splits. Evaluate exported scores, move ordering on held-out games, Python/C++ parity and search throughput. Freeze a candidate before a fresh paired 250 ms match against the current material-prior export, with QDepth 2, PVS off and FastQLeaf off for both. Use independent openings for any subsequent match against AlphaZero.

## Reproduce the teacher comparison

From the chushogi checkout:

```sh
nice -n 15 taskset -c 12-13 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /tmp/chu-research-env/bin/python research/diagnostics/sibling_labels642.py \
  /home/ei/Downloads/iter_0642.pt research/runs/sibling-labels642-points-v2
```

The driver verifies the teacher and engine files against the original audit and saves one resumable result per development game. [Diagnostic driver](../diagnostics/sibling_labels642.py)
