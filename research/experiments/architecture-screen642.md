# Screening NNUE input designs for chu shogi

This pilot asks which pieces benefit from separate friendly and opposing piece-square weights. In the signed baseline a friendly piece adds a row and an opposing piece subtracts the corresponding row after orienting the square. Pieces at corresponding squares can cancel. Untying a role gives its pieces separate friendly and opposing rows, while one shared network still learns from games of both colors. This changes the information available to the hidden layer. It also changes inference cost because the current engine maintains both perspectives for every model using untied rows.

## Design

Cross five input designs with accumulator widths 16 and 64. Keep all rows signed, or untie square rows for lions only, royals only, both groups, or all 39 roles. Lions here include native lions and promoted kirins. Royals include kings and crown princes. The role-count rows and special-state rows stay shared in every design. A compact set of training rows expands to either the signed or dual-perspective integer format already supported by the playing engine. For partially untied models the exporter copies tied rows into both banks. The engine therefore pays the full two-bank update cost even when just two roles are untied.

All designs start with the same material-prior 642 evaluation, with identical values for the two banks on initialization. All use the frozen material-and-advancement channel, a ±284.375 cp residual cap, the same value-plus-sibling-ranking objective, and the previous 16-epoch Adam schedule. Width-64 fits retain the same zero-readout initialization of the added channels as the earlier width experiment. The pilot varies the feature inputs and width under this particular optimizer. [Previous training recipe](width-cap642.md)

Only the existing training partition of the iteration-642 searched corpus enters the screen. Assign its 815 games to three folds with seed 1264200. Check that no effective signed root or child input occurs in two source games. Fit on two folds and predict the third, cycling through all folds and using three training seeds per design. Each temperature is calibrated on its fitting games. The 410-root validation partition, prior scored match openings and game outcomes supply no labels to this screen. These are development trajectories previously used by the project. A subsequent strength claim needs independent matches. [Label provenance](sibling-train642.md)

Evaluate the actual C++ exports. Use ordinary children searched at both budgets. Compare integer mover-side scores for each sibling pair at least one percentage point apart at 64 simulations with distinct labels at 256. Give the model half credit for a tied prediction. Pool eligible out-of-fold predictions and average scores across seeds. Report absolute expected-points error separately. Resample the 815 source games 10,000 times with seed 1274200. For the nine differences from signed-16, take the 95th percentile of the maximum absolute centered bootstrap difference to give simultaneous descriptive bands, conditional on the fits. Shared fitting folds and training-seed variation limit interpretation. The screen estimates teacher prediction on sampled siblings. It has no playing-strength endpoint.

The driver checks the pre-expansion integer reference against the loaded C++ engine on every held-out child for every fit, including children excluded from scoring. Every export runs the engine's make/undo, perft and search checks. The fixed-depth speed diagnostic uses 36 common development positions, depth 2, QDepth 2, PVS off, two sweeps in reversed order. It uses the first fold and first seed of each design, fixed in advance. Different evaluations can change the tree, so the timings include both evaluation cost and changes in search work. [Driver](architecture_screen642.py)

## Results

The 90 fits consumed 77.5 seconds of fitting and export time in total on one AMD Ryzen 9 9955HX core. This excludes data preparation, engine verification, the search benchmark and the earlier cost of generating teacher labels. Results below pool predictions from the held-out fold for every source game, averaged over three seeds. The ordering denominator is 1,985 sibling pairs per seed. The value-error denominator is 4,322 ordinary children per seed. These populations differ from the 463 pairs and 1,069 children used in the previous width experiment. [Configuration](../results/architecture-screen642/config.json) · [Per-design scores, intervals, benchmark and export hashes](../results/architecture-screen642/summary.json)

| Independently weighted friendly and enemy square rows | Width 16 ordering | Width 64 ordering | Width 16 value error (pp) | Width 64 value error (pp) |
|---|---:|---:|---:|---:|
| None (signed baseline) | 49.34% | 49.47% | 7.055 | 7.433 |
| Lions | 49.44% | 49.99% | 7.052 | 7.432 |
| Royals | 49.11% | 49.45% | 7.063 | 7.439 |
| Lions and royals | 49.20% | 49.80% | 7.058 | 7.437 |
| All piece roles | 49.19% | 49.62% | 7.091 | 7.468 |

The highest ordering score, width 64 with untied lions, exceeded signed-16 by 0.65 percentage points. Its simultaneous 95% band was −1.21 to +2.52 points. All nine bands included zero. Width 16 gave lower value error within each input design. On the 36 depth-two positions, the prespecified lion-64 export visited 1,510,568 nodes in 1.534 seconds and the signed-16 export visited 511,404 in 0.529 seconds. Their rates were 985,000 and 967,000 nodes/s. Different search trees account for most of this timing difference. One export per design was benchmarked. Width 16 with signed inputs remains the playing baseline.

The 90 C++ exports agreed with the compact integer reference on 147,420 held-out model/child comparisons. Each passed the engine test suite. As a control, fitting both signed widths on the entire original training partition at seed 1234200 reproduced the previous doubled-cap exports byte for byte. An independent tally reproduced every export hash, aggregate metric and simultaneous band.

The signed input can cancel opposing pieces on corresponding mirrored squares. Among the 4,322 ordinary training children, 3,412 contain at least one such piece-square cancellation, 12 contain a lion cancellation, and 90 contain a royal cancellation. Only 65 children from 23 games have multiple royals on either side, and only 19 children carry the last-lion-capture flag. Untying lion or royal rows can change scores even on boards without a cancellation. These counts explain why dedicated heads for rare cases need more examples. A future screen could test the distance from a lion to the nearest surviving enemy royal and measure the coverage and incremental update cost of that feature.

## Reproduce

Run from the chushogi checkout with the existing binaries and frozen label archive. The same command verifies the saved export hashes, resumes at completed fits, and rebuilds the summary. Partial fits restart. Generated fold models and per-game counts are under `research/runs/architecture-screen642`. They are cross-validation models. The public manifest records the source hashes, fold assignments, seeds and configuration.

```sh
nice -n 10 taskset -c 4 env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/chu-research-env/bin/python research/experiments/architecture_screen642.py
```

## Training tools

Bullet at revision `5d70177680437b7c0ddf958bd4722d95afa78b0c` is an MIT-licensed domain-specific GPU training library. Its examples progress from sparse inputs to bucketed features and multilayer outputs, and its Ataxx example supplies a game-specific record format and input mapper. A chu shogi integration would need its own sparse encoder with signs and promotion provenance, grouped sibling labels and ranking objective, cap enforcement, and matching quantized export. A parity test against the existing encoder and C++ evaluator would make a useful first porting milestone. [Bullet](https://github.com/jw1912/bullet/tree/5d70177680437b7c0ddf958bd4722d95afa78b0c) · [Ataxx example](https://github.com/jw1912/bullet/blob/5d70177680437b7c0ddf958bd4722d95afa78b0c/examples/ataxx.rs) · [License](https://github.com/jw1912/bullet/blob/5d70177680437b7c0ddf958bd4722d95afa78b0c/LICENSE)

Stockfish publishes its own nnue-pytorch trainer (consulted revision `0a71e649bdcccee5fab0cfb51ea08a34c8776ec4`). For example, the SFNNv9 merge documents multistage PyTorch training, subsequent tuning, and which candidates passed at which playing budgets. Distributed Fishtest games provide the playing-strength evidence. The local screen uses CPU PyTorch and the repository's existing evaluator and data. [Trainer](https://github.com/official-stockfish/nnue-pytorch/tree/0a71e649bdcccee5fab0cfb51ea08a34c8776ec4) · [Documented training run](https://github.com/official-stockfish/Stockfish/commit/0716b845fdef8a20102b07eaec074b8da8162523) · [Fishtest](https://github.com/official-stockfish/fishtest)
