# Wide chu shogi NNUE experiments

## Architecture under test

The earlier “1,024-channel” experiments used a 1,024-wide sparse feature accumulator, but their learned score head could still concentrate most of its weight into a handful of paths. This experiment keeps the accumulator and adds two trainable clipped layers (32 and 32 units) before the scalar residual score. The static material score remains an authoritative bypass. The 5,800 signed sparse inputs comprise role counts, role-square features, last-lion-square flags, and tempo; promotion changes the piece role represented. Search owns history-dependent repetition and terminal state. The learned layers read the clipped accumulator. Current experimental exports use the `CHUNN007` format.

Accumulator rows are int16 at scale 256. The dense layer weights use int16 at scale 1,024, biases use scale 256, and the output uses scale 2,048. The trained residual is capped at ±284.375 cp. Move make/unmake updates the active sparse rows; static terminal outcomes remain authoritative in search.

The exporter now supports accumulator widths 1,024 and 2,048. At initialization the wider network reproduces the inherited 16-unit evaluator; new paths then learn from the same value-plus-ranking objective. A 2,048-wide, 32×32 export passed the native engine checks and independent Python integer-inference parity. These checks establish implementation correctness, not playing strength.

## Frozen-data results and active runs

The first architecture pilot used the sealed AlphaZero iteration 742 data so only the readout architecture changed. On 127 game-disjoint development games, the 32×32 model trained for 3,648 updates had 51.88% sibling-move ordering agreement versus 53.70% for the 8-unit control. The paired game-bootstrap 95% interval for its +1.82 percentage point difference was [-0.09, +3.77]. Value MAE was nearly tied (8.515 versus 8.482 percentage points). This was inconclusive label-fit evidence, not a strength result.

That 1,024-accumulator 32×32 candidate then scored 38.19% in 144 games against the 8-unit engine at 250 ms/move (50 wins, 10 draws, 84 losses; paired-bootstrap 95% interval 30.9–45.5%). The rules are `lishogi`, fourfold repetition, and a 1,000-ply cap; engines use one thread and QDepth 2. Full records are in `results/wide-stack742/match-250-v3/`. The larger readout did not compensate for its inference cost in this match.

An iteration-842 teacher-label pilot used 256 training and 64 game-disjoint development roots sampled from sealed iteration-742 trajectories, with 64/256 simulation child labels. Its 842-selected root move matched the iteration-742 choice on 63.75% of roots; among shared child-position comparisons, 13.8% of pairwise preferences reversed. Label generation took about 2,460 seconds on two CPU workers. This confirms the newer teacher changes supervision enough to justify a larger dataset, while showing why its labels must be kept distinct. [Pilot driver and receipts](teacher842_pilot.py) · [Frozen plan and results](../results/teacher842-pilot/).

The first 842 fit comparisons used a function-preserving widening initializer. A later gradient audit found a critical flaw: every added unit started with zero activation and zero output weight, so all gradients into the added paths were exactly zero. The first-layer extra rows had 0/24,552 nonzero gradient elements; all extra second-layer rows, biases, and readout weights also had zero gradients. Those pilot and scale-up curves therefore did not test added capacity; they are retained as historical results, not evidence against wide NNUE. The separate 742-data strength match above used the network's random active initializer and remains a valid result for that trained candidate.

All 1,151 iteration-842 roots are now labeled: 1,024 training roots and all 127 available game-disjoint validation games. The source was the sealed 742 self-play trajectories, under `lishogi`, with 64 teacher root simulations and 64/256 child-label budgets. The scale-up quotas were 203/203/202/160 training roots across early, middle, late-middle, and late ply bands. Existing 320 labels were reused. The frozen plan and source hashes are in `results/teacher842-scaleup/`.

A corrected matched learning curve ran on these same labels. It retains the original control path, gives new units seeded random active paths and a small ±0.001 output readout, and checks that the starting score differs by at most 3 cp while gradients reach every added layer. In the first-batch smoke test the maximum control-score change was 0.164 cp and all added parameter groups had nonzero gradients. After 64 passes, the 32×32 model reached 47.46% ordering agreement and 8.77 pp value MAE versus 46.95% and 8.82 pp for the control. The differences (+0.51 pp ordering, −0.05 pp MAE) remain uncertain (paired 95% intervals −4.52 to +6.44 pp and −0.36 to +0.26 pp). This is the first valid 842-data capacity comparison, but it is not yet evidence of a meaningful gain. Reports are under `results/teacher842-scaleup-fit-active/`.

The corrected run command is:

```sh
/tmp/chu-research-env/bin/python research/experiments/teacher842_fit.py \
  --labels research/results/teacher842-scaleup/labels.json.gz \
  --pilot-config research/results/teacher842-scaleup/config.json \
  --out research/results/teacher842-scaleup-fit-active \
  --run research/runs/teacher842-scaleup-fit-active --train-roots 1024 \
  --endpoints 32 128 512 2048
```

A 2,048-wide model was trained for 3,648 updates with three independent seeds on the same sealed 742 data. This directly tested whether doubling accumulator capacity helps under a fixed objective and update budget. Future teacher-generated labels should use the user-designated AlphaZero iteration 842 checkpoint, whose SHA-256 is `f362a57b7202ef11aa4410485ec06ee43ac16bc3c8b9766f93eb128472b72994`.

The first 2,048-wide seed has completed in 720.5 CPU seconds. Its quantized export is 23.9 MB (about 11.9 million int16 parameters). On the development set it reached 52.94% sibling-ordering agreement and 8.389 percentage points value MAE. After all three seeds completed, the usage audit found all 2,047 accumulator coordinates active on at least one development position, all 32 units in both hidden layers active, and all 32 quantized output weights nonzero. The effective output width was 31.96/32 across seeds. This confirms the tested head uses its full compact readout, while the larger 2,048-wide model still needs playing-strength evidence. The native tests and Python/C++ score parity pass.

Across all three seeds, the 2,048 model had 52.94% ordering agreement versus 53.70% at width 1,024 (difference −0.76 percentage points; hierarchical whole-game/training-seed 95% interval [−3.46,+1.84]). Value MAE improved from 8.515 to 8.428 percentage points (difference −0.087; interval [−0.215,+0.040]). These label metrics do not resolve strength.

On the 36-position fixed-work benchmark, the 2,048 accumulator took a median 7.32 μs per incremental update and 40.95 μs per full refresh/evaluation, versus 3.63 μs and 20.53 μs for the 1,024 model. Fixed depth 1/QDepth 0 searched the same 6,836 nodes, with 78.3 ms versus 60.8 ms total time, about 22% lower throughput for width 2,048. The pending equal-time match tests whether its label-fit behavior compensates for that cost.

## Reproduction

Run from the repository root with the research Python environment:

```sh
/tmp/chu-research-env/bin/python research/experiments/stacked_nnue742.py fit \
  --ft 2048 --first 32 --second 32 --updates 3648 \
  --seeds 1234210 1234211 1234212 --device auto
/tmp/chu-research-env/bin/python research/experiments/stacked_nnue742_usage.py
/tmp/chu-research-env/bin/python research/experiments/stacked_nnue742_compare.py
/tmp/chu-research-env/bin/python research/experiments/stacked_nnue742_bench2048.py
```

The trainer saves optimizer state every 128 updates and resumes from `last.pt` when the recipe matches. `--device auto` selects CUDA when the installed PyTorch build supports it; otherwise it uses CPU. The present host has CPU-only PyTorch and no NVIDIA GPU. CPU training remains viable for these small pilots; an RTX 5070 would be useful for faster sweeps over much wider layers, larger batches, and longer 842-derived datasets. It is not needed for inference, correctness testing, or the current pilot.

The first 2,048 run’s exact command and actual seed list are recorded in `results/wide-stack742/ft2048-32x32-u3648/execution.json`; its exact trainer source is archived beside that receipt. A manifest helper initially wrote the module’s default seeds instead of the CLI override, so the execution receipt is the authority for that run. The helper now records the requested CLI seeds correctly for new runs.

The experiment adapts ideas from feature accumulators and layered NNUE inference, but contains no copied Stockfish, YaneuraOu, Bullet, or BulletOu implementation or training data; repository licensing has not been changed. Revisions consulted during the design review: Stockfish `96b1f64ec4b4bf725e6e5443fe99d14bac003f81`, YaneuraOu `550a822a8e87ea893f4e78fc40d8f0cd5aefa80e`, Bullet `d8a6bee2654fa47c2ac826a5562d72287d703016`, and BulletOu `82a8d34dd0f94963f99adcfa87cce43588ba0daf`.
