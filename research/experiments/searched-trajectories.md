# Training on positions from searched games

The original 16-unit signed NNUE learned from games in which six of every seven plies were uniform random moves. This pilot kept the network and the supervised target fixed. After ten random legal opening plies, the handcrafted alpha-beta engine chose every move at depth 2 with one quiescence ply. Every seventh ply starting at ply 10, a separate depth-1 search with one quiescence ply supplied the side-to-move target. Both searches received the game history. Rules were lishogi with fourfold repetition and the 1,000-ply draw cap, with board outcomes checked first. Each record includes its moves and terminal result. Material at the cap does not determine the result.

Eight timing games from seeds 710000–710007 took 2.07 seconds on four physical cores of a Ryzen 9 9955HX. All eight were Sente wins. A fresh 128-game run from seeds 711000–711127 took 42.17 seconds on those cores and produced 5,178 labels in 37,127 plies. Results were 67 Sente wins, 58 Gote wins and three capped draws. The median length was 255.5 plies. Just 263 labels came from ply 500 or later. The frozen NNUE–AlphaZero matches had 35 capped draws in 128 games across the two time controls. Those matches used different players and budgets and their openings were kept out of this training run. [Match report](../results/iter0542/REPORT.md)

The 12-epoch signed fit took 5.38 seconds on one CPU core. Whole-game splitting, duplicate removal and the trainer's forced-score exclusion left 4,116 training and 997 validation positions. The table gives mean absolute error in pawns against the same shallow searched target. The original fit used 14,229 training positions. Each fit selected its checkpoint on its own validation set, and neither validation set measures playing strength.

| Validation positions | Original signed NNUE | New signed NNUE |
|---|---:|---:|
| Original generator (3,387) | 4.17 | 6.42 |
| Depth-2 engine games (997) | 5.77 | 3.50 |

The referee replayed all 128 games to the recorded first terminal position. An independent generation of seed 710002 reproduced the moves and byte-identical labels. Python and C++ integer inference agreed on all 287 export fixtures. The new network's SHA-256 is `6667838e3efe35336b00e8cf03e5383bce6776cd401191bff9d0c180ca6b112a`. The data manifest records the git revision, binary and generator digests. Per-game logs also contain a digest of each training file.

## Reproduce

Run from the chushogi checkout with the CPU NumPy environment used for the signed pilot. Repeating the commands resumes at completed games and epochs.

```sh
make -j3 chushogi-gen chushogi-ab ab-lab
RUN=research/runs/trajectory-calibration
PY=/tmp/chu-research-env/bin/python
taskset -c 4-7 python3 research/experiments/searched_trajectories.py "$RUN/data" --seed 710000 --games 8
taskset -c 4-7 python3 research/experiments/searched_trajectories.py "$RUN/pilot128" --seed 711000 --games 128
OPENBLAS_NUM_THREADS=1 taskset -c 4 "$PY" research/train.py "$RUN/pilot128" "$RUN/signed128" --features signed --epochs 12 --seed 37 --split-seed 37
"$PY" tests/ab_export_test.py "$RUN/signed128/best.nnue"
```

## Next experiment

Compare a random-heavy training set with a mixture containing fresh handcrafted self-play and signed-NNUE versus handcrafted games with colors reversed. Match the number of training positions, keep paired openings together across splits, use the same signed network and shallow teacher for both arms, and record coverage by ply, remaining material and number of royals. Use a separate set of fresh engine games to check performance in later phases. Play the exported models against one another with the same search, paired fresh openings and a prespecified elapsed-time match. Revisit the frozen AlphaZero opponent after that comparison.
