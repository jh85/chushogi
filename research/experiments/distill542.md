# Distilling iteration 542 into alpha-beta evaluators

The teacher is the supplied `iter_0542.pt`, step 108600, SHA-256 `8a5025af08251c6498f51e9b859796e7fe2cb429868157018b52cc022f2c494f`. Each labelled board is a nonterminal position from a searched game. The labeler replays the moves, including lion and promotion state, counts prior occurrences and encodes the current ply. It runs the frozen PyTorch network in evaluation mode and stores its three softmax probabilities in win, draw, loss order from the side to move. Six histories covering both sides and zero, one or two prior occurrences agreed with the deployed AZ root WDL to within 0.00014 per probability. The deployed inference pipe uses half-precision transport.

The student learns the scalar target `round(600 × (P(win) − P(loss)))` in engine score units. A draw has target zero and 100 units correspond to 1/12 of an expected game point. The 600-unit scale is an experimental choice. Teacher policy logits, MCTS visit counts, searched root values and actual game results do not enter the loss. The students receive signed piece, square, tempo and lion-state features. The teacher also sees ply and repetition; the student's search handles terminal positions and draw rules. A nonterminal student prediction can exceed the teacher target range.

## Fit and held-out prediction

The corpus has 128 handcrafted engine-play trajectories (seeds 711000–711127), ten random opening plies, depth-2 play, QDepth 1, a sample every seven plies starting at ply ten. Rules are lishogi, fourfold draw, 1,000-ply cap, board outcomes first. There were 5,178 raw labels. Signed input deduplication and an 80/20 whole-game split yielded 4,156 training and 1,010 validation positions. Both widths used the same game split, seed 37, 12 epochs, Adam, minibatch order, Huber objective and best-validation checkpoint selection. The material accumulator's output weight starts at zero for value distillation. The scalar NNUE uses integer weights at inference. [Trajectory design](searched-trajectories.md)

Another 32 games (seeds 725000–725031) were held out from training and checkpoint selection. Of 1,361 rows, three repeated signed inputs within this test corpus. Prediction error is the mean absolute difference between the **deployed C++** score mapped back to expected game points and the unrounded teacher value `P(win) + P(draw)/2`. Student estimates are left unclipped. A constant 0.5 scored 0.304 MAE.

| Measurement | Signed 16 | Signed 64 |
|---|---:|---:|
| Trainable weights | 92,816 | 371,264 |
| Export bytes | 185,640 | 742,546 |
| CPU training seconds | 5.53 | 19.68 |
| Fresh-game expected-score MAE | 0.0856 | 0.1170 |
| Predictions outside [0, 1] on 1,358 test positions | 19 | 98 |
| Median make/eval/undo, ns | 65 | 152 |
| Median search nodes/s | 557,556 | 546,475 |

The 64-unit student's excess error was 0.0314 game points. The 95% percentile bootstrap interval was 0.0227–0.0412, resampling whole test games with 10,000 draws and seed 37. This describes uncertainty over the tested game distribution for two fixed trained networks. Both fits used one training seed. The benchmark used six alternating measurements on CPU 4, examining 38,381 legal move edges and the existing single-thread depth-3, QDepth-1 search suite. The students chose different search trees. [Fresh-game audit](../results/distill542-audit.json) · [Benchmark runs](../results/distill542-bench.json)

The hardware was a Ryzen 9 9955HX. Labelling took 31.07 seconds for the 128 games and 9.27 seconds for the 32 new games on separate groups of four physical CPU cores, PyTorch FP32, batch 16, no GPU. Fitting used one core per student and one BLAS thread. These timings exclude game generation, which took 42.17 and 10.90 seconds respectively on four cores.

## Paired playing test

At 24 ms/move the **16-unit student won 16 games out of 16** against the 64-unit student. Eight independent ten-ply openings (seeds 739000–739007) were each played twice with colors reversed. Four single-core match workers used CPUs 8–11, one game at a time per worker, a 10 ms common clock allowance, QDepth 2 and otherwise default conservative search. All 16 games replayed to the recorded first terminal ply. Fourteen ended by royal capture and two by the bare-king rule. Median completed depth was two for both players. The two-sided 95% paired Hoeffding interval for the smaller student's score is 52.0%–100%. This was a short-clock comparison between the distilled students. Performance against AlphaZero and against handcrafted-supervised students remains unmeasured for these exports. [Complete match records and configurations](../results/distill542-match.json.gz)

## Reproduce

Use the chushogi checkout and the installed CPU PyTorch/NumPy environment. The data manifest pins the checkpoint, move histories, source data, labeler, encoder, referee, PyTorch version and settings. Rerunning resumes at finished games or completed epochs. Use a fresh run directory for different binaries or label settings.

```sh
make -j3 chushogi-gen chushogi-ab chushogi-az ab-lab ab-tests
PY=/tmp/chu-research-env/bin/python
AZ=/home/ei/Downloads/iter_0542.pt
RUN=research/runs/distill542-repro
taskset -c 4-7 python3 research/experiments/searched_trajectories.py "$RUN/train-games" --games 128 --seed 711000
taskset -c 8-11 python3 research/experiments/searched_trajectories.py "$RUN/test-games" --games 32 --seed 725000
taskset -c 4-7 "$PY" research/distill.py "$RUN/train-games" "$AZ" "$RUN/labels"
taskset -c 8-11 "$PY" research/distill.py "$RUN/test-games" "$AZ" "$RUN/test-labels"
OMP_NUM_THREADS=1 "$PY" tests/ab_teacher_test.py "$RUN/train-games" "$RUN/labels" "$AZ"
for width in 16 64; do
  OPENBLAS_NUM_THREADS=1 taskset -c 4 "$PY" research/train.py "$RUN/labels" "$RUN/net$width" \
    --width "$width" --features signed --epochs 12 --seed 37 --split-seed 37
  "$PY" tests/ab_export_test.py "$RUN/net$width/best.nnue"
  ./ab-tests "$RUN/net$width/best.nnue"
done
"$PY" research/experiments/distill_eval.py "$RUN/labels" "$RUN/test-labels" "$RUN/test.json" \
  "$RUN/net16/best.nnue" "$RUN/net64/best.nnue"
for lane in 0 1 2 3; do
  python3 research/match.py "$RUN/match/block$lane" --cpu "$((8+lane))" --pairs 2 \
    --all-openings --seed "$((739000+2*lane))" --qdepth 2 --ms 24 --grace 10 \
    --a "$RUN/net64/best.nnue" --b "$RUN/net16/best.nnue" &
done
wait
```

The 64-unit version uses `CHUNN003` followed by five unsigned little-endian 16-bit fields (layout 1 signed or 2 color, width 64, feature count, row scale 256, output scale 128), feature-major int16 rows and an int16 output vector. Its active accumulator occupies 256 bytes per perspective. Even with 290 active feature rows, arbitrary int16 weights sum within int32; clipped products and score scaling use int64. The loader also reads the original 16-unit formats. Python and C++ integer outputs agreed on all 287 export fixtures for both students. The 64-unit accumulator passed 38,381 make/undo comparisons and the random trajectory suite. Refitting the previous 16-unit handcrafted-supervised control produced its original file byte for byte.

For a larger run, broaden the training distribution to include games played by NNUE and AlphaZero, preserve separate final openings, and repeat both widths over several training seeds. MCTS-root distillation would be a separate teacher with a fixed simulation budget and a higher labelling cost.

Resuming the 64-unit fit after six epochs and completing epoch 12 produced the identical exported network.

## Was the width difference introduced by export?

BulletOu compares floating-point validation with exact integer inference and supports resumable sweeps over training settings. This prompted a check using our existing checkpoints. The reference reviewed was the MIT-licensed `shogi-support` revision `df9fea0feb6a4ef7bf51d42e47cc471303feac62`. [Integer validation](https://github.com/yaneurao/BulletOu/blob/df9fea0feb6a4ef7bf51d42e47cc471303feac62/docs/en/advanced/quantized-nn-bin.md) · [Training sweeps](https://github.com/yaneurao/BulletOu/blob/df9fea0feb6a4ef7bf51d42e47cc471303feac62/docs/en/advanced/grid-search.md)

On the same 1,010 development positions from split seed 37, we compared the selected floating-point weights (`best_w`, `best_o` in `last.npz`) with USI `eval` using the corresponding `best.nnue`. The table uses expected-score percentage points, with 12 engine score units per point. The first two columns measure absolute error against the rounded teacher label. The third measures the mean absolute change of individual predictions during export and integer inference.

| Student | Float error | C++ integer error | Change per prediction |
|---|---:|---:|---:|
| Signed 16 | 9.32 | 9.32 | 0.095 |
| Signed 64 | 11.28 | 11.26 | 0.118 |

The wider student already had higher validation error before export. This check leaves open how the data, initialization and training settings affect each width.
