# Independent review: why has wider NNUE not won?

## Request for the reviewer

Please independently inspect this repository's chu shogi NNUE training and evaluation work and explain why wider models have generally failed to beat smaller ones. Do not assume that more training positions are the answer: several width experiments trained on exactly the same data, labels, seeds, loss, and update schedule. Identify possible architecture, initialization, optimizer, quantization, objective, data-label, and search-speed issues. Verify the conclusions from code and receipts rather than relying on this summary alone.

Please return:

1. Any bugs or unfair comparisons that could explain the results, with file/line references.
2. Which width results remain valid evidence and which do not.
3. The smallest decisive follow-up experiment, reusing frozen data where possible. State what result would support or reject each hypothesis.
4. Any additional measurements needed to know whether the wider model's channels receive useful updates and survive integer export.

## Repository and terminology

- Checkout: `chushogi`; repository revision at handoff: `ea6f874e5cad3ba8ccaf08bd2268a0f4e5a5481d`. The working tree contains many uncommitted research and engine changes; use each experiment manifest and source hash as the authority for the tested code.
- The phrase **width 1,024** has referred to more than one dimension. In the signed linear models, it is the sparse feature accumulator width (including a frozen material coordinate); the scalar readout is not 1,024 hidden units. In the later `CHUNN007` models, the feature accumulator is 1,024 or 2,048 wide and is followed by two hidden layers, usually 32×32.
- The recent 8-unit versus 32×32 experiment held the feature accumulator at 1,024 in both arms. It compared readout heads, not a 16-wide accumulator against a 1,024-wide accumulator.
- Most labels are AlphaZero search-derived values and sibling rankings. Offline ordering and value error measure agreement with that teacher; neither alone proves playing strength.

## Strongest controlled evidence that smaller can win

### Same data, independently trained feature widths: 16, 256, 1,024

`research/experiments/independent-width642.md` and `research/results/independent-width642/REPORT.md` describe nine fits with three matched seeds. All widths used the same 1,814 training roots (4,681 ordinary children), same signed features, material prior, loss, seeds, root order, 16 epochs, Adam learning rate 0.002, ranking weight 0.1, cap, and precision.

| Feature accumulator width | Held-out sibling ordering | Teacher value MAE | Nonzero new output channels |
|---:|---:|---:|---:|
| 16 | 48.56% | 6.291 pp | n/a |
| 256 | 45.79% | 6.575 pp | 47–53 of 255 |
| 1,024 | 46.22% | 6.579 pp | 44–59 of 1,023 |

Game-bootstrap intervals included small improvements as well as losses, so this is evidence that the larger models did not improve under this recipe, not proof that width is harmful. Importantly, this comparison really did use the same dataset for every width. The wide fits changed all new input columns at export precision, but the original 15 positional readout coefficients ended at zero in all wide exports. The wider networks placed the capped correction on only about 4–6% of their added channels.

### Same data, accumulator width 16 versus 64 and two correction caps

`research/experiments/width-cap642.md`, `research/results/width-cap642/summary.json`, and `research/results/width-cap642/match/REPORT.md` describe a four-cell experiment on the same 1,638 roots, 815 training games and same loss/training protocol. On the larger correction cap, width 16 had 47.19% validation ordering and 6.208 pp MAE; width 64 had 45.39% and 6.427 pp. The wide model also had lower training ordering (67.07% versus 68.59%). All intervals included zero. In wide exports, 42–45 of 48 new residual channels had nonzero readouts, but all 15 inherited positional readouts rounded to zero. This points to a readout/training-dynamics question, not merely a lack of examples.

### Direct playing-strength tests

`research/experiments/joint-width-match642.md` and `research/results/joint-width-match642/REPORT.md` contain a paired, side-reversed 480-game match. The 16-channel engine scored 71.35% (333 wins, 19 draws, 128 losses; 95% interval 67.71–74.90%) against the 1,024-channel engine at 250 ms/move. Both used frozen epoch-32 value-plus-ranking models trained on the same expanded iteration-642 data, same search source/options, and one CPU thread. The 1,024-channel player searched about 262k nodes/s versus 742k for width 16.

The same openings were also tested at longer clocks in `research/experiments/joint-width-clock642.md` and `research/results/joint-width-clock642/REPORT.md`. The 1,024-channel score was 30.9% at 1 second/move and 23.6% at 8 seconds/move. These results apply to those frozen networks and this implementation; they do not isolate evaluation quality from throughput.

## Larger stacked models

### 1,024 versus 2,048 feature accumulator, both with 32×32 heads

`research/results/wide-stack742/ft2048-vs-ft1024.json` compares three seeds at 3,648 updates on the same sealed iteration-742 data. Width 2,048 had 52.94% ordering versus 53.70% at width 1,024 (difference −0.76 pp; interval −3.46 to +1.84). MAE was 8.428 versus 8.515 pp (difference −0.087; interval −0.215 to +0.040). `research/results/wide-stack742/ft2048-32x32-u3648/usage.json` reports all feature coordinates and all 32 units in both hidden layers active. `research/results/wide-stack742/throughput-ft2048.json` measures about 22% lower fixed-search throughput for width 2,048. This comparison is inconclusive about value quality and shows a real speed cost.

### 32×32 head at 250 ms/move

`research/results/wide-stack742/match-250-v3/summary.json` reports the trained 1,024-accumulator 32×32 candidate scoring 38.19% in 144 games against the 8-unit engine (50 wins, 10 draws, 84 losses; paired interval 30.9–45.5%). This candidate was trained from the normal randomized `StackedNNUE` initialization, not the faulty function-preserving initializer described below. Treat this as a valid result for those frozen exports, rules, and clock.

## Important bug in the recent 842 capacity comparison

The initial 842 fit script, `research/experiments/teacher842_fit.py`, used `initialize_wide()` to embed an 8-unit function exactly into a 32×32 network. That implementation zeroed all added first-layer weights and all added readout weights, while setting their biases to values that produce exactly zero activations. Consequently, the extra 24 first-layer units and extra output paths stayed at zero forever. A backward pass on the actual labels confirmed exactly zero gradients for every added parameter group. The fit comparisons in:

- `research/results/teacher842-pilot-fit/`
- `research/results/teacher842-scaleup-fit/`

are **not valid tests of extra capacity**. They are retained for provenance but must not be used to conclude that a properly trainable wider head cannot learn. The labeling data itself remains usable.

The initializer was repaired in `teacher842_fit.py`: added paths use seeded random weights and small ±0.001 readout coefficients. On the first 32-root batch, the maximum score change from the control was 0.164 cp and all added parameter groups received nonzero gradients. The corrected run is in `research/results/teacher842-scaleup-fit-active/`.

That corrected comparison uses the same 1,024-root training set and the same 127 game-disjoint validation roots for both arms, three matched seeds, same optimizer/loss, and 1/4/16/64 data passes. At 64 passes, the 32×32 head had 47.46% ordering and 8.770 pp MAE versus 46.95% and 8.816 pp for the 8-unit head. The differences (+0.51 pp ordering, −0.046 pp MAE) have wide paired intervals (−4.52 to +6.44 pp; −0.355 to +0.257 pp). This is a valid but inconclusive comparison; it is not a strength match.

## Why "just add more data" is not yet an adequate explanation

The 16/256/1,024 width fits above already shared the same frozen training set. Extra positions may still help in other settings, but data size alone cannot explain that within-experiment width ordering. In the corrected 842 experiment, both heads again used identical data. At the final checkpoint the wide head fit training ordering somewhat better (79.11% versus 77.36%) while held-out ordering was only 0.51 points higher, with large uncertainty. This could reflect modest useful extra capacity, overfitting, optimization differences, label noise, or simply an underpowered validation set; the receipts do not distinguish these explanations.

The independent-width exports also show two potentially important properties that merit review:

- Added sparse feature rows are modified during training, yet only a minority of added channels have nonzero exported readout weights.
- The L1 correction projection and zero-readout warm start can affect how quickly output channels become useful. Check whether larger widths need a width-aware learning-rate schedule, initialization, optimizer state, or a different readout parameterization.

Do not infer that every wide model has dead channels: the 2,048/32×32 usage audit found all hidden units active, and the dead-path problem was specific to the exact-function widening helper used in the flawed 842 comparisons.

## Questions to investigate

1. Reproduce the fixed-seed width-16/256/1,024 fit and trace per-channel forward activation, gradient norm, optimizer update, readout weight, clipping/saturation, and exported integer weight over time. Which added channels learn a useful contribution, rather than merely changing their feature-table values?
2. Is the shared ±284.375 cp L1 correction cap appropriate as channel count changes? Does projection or quantization force the wide network to distribute a limited budget inefficiently? Test this separately from architecture changes.
3. Are widths compared at equal epochs, equal optimizer updates, equal examples processed, or adequate convergence? The historical experiments use fixed epochs/update budgets; inspect each recipe and propose a fair schedule without selecting on final-match material.
4. Does an ordinary scalar readout of a large sparse accumulator have enough interaction capacity for chu shogi, or are piece-piece, lion/royal, threat, or phase interactions missing? Distinguish feature representation from channel count.
5. Do value-plus-ranking labels and their search budgets provide a useful learning signal for wide models? Check teacher noise, target calibration, pair filtering, and whether the 64/256-simulation labels agree with deeper search on the difficult positions.
6. Does export preserve useful wide-model behavior? Compare float, quantized Python, and C++ scores, including channel-level contribution and clipping on the same reachable positions.
7. How much of the playing deficit is evaluator quality versus speed? Use fixed-tree/equal-node diagnostics for evaluator quality, then equal-elapsed-time games for practical strength.
8. What single experiment would distinguish these hypotheses most efficiently using the already sealed common data? State its preregistered metric and stopping/sample policy before running it.

## Reproduction and key files

- Independent 16/256/1,024 fit: `research/experiments/independent_width642.py`; recipe and hashes in `research/results/independent-width642/config.json`; summary in `research/results/independent-width642/summary.json`.
- Width/cap factorial experiment: `research/experiments/width_cap642.py`; report and diagnostic artifacts in `research/results/width-cap642/`.
- 16-vs-1,024 match: `research/experiments/joint_width_match642.py`; report/config/games in `research/results/joint-width-match642/`.
- 1,024-vs-2,048 fit and benchmark: `research/experiments/stacked_nnue742.py`, `stacked_nnue742_compare.py`, `stacked_nnue742_bench2048.py`; results in `research/results/wide-stack742/`.
- 842 label scale-up: `research/experiments/teacher842_scaleup.py`; labels and frozen source/game split in `research/results/teacher842-scaleup/`.
- Corrected 842 readout comparison: `research/experiments/teacher842_fit.py`; valid outputs in `research/results/teacher842-scaleup-fit-active/`.
- Current architecture/experiment narrative: `research/experiments/wide-nnue.md`.

The experiments use the repository's `lishogi` rules, fourfold repetition, and the recorded per-run match time controls. The AlphaZero teacher used for 842 labels is frozen by SHA-256 `f362a57b7202ef11aa4410485ec06ee43ac16bc3c8b9766f93eb128472b72994`. No Stockfish, YaneuraOu, Bullet, or BulletOu code, networks, or training data were copied into these experiments.
