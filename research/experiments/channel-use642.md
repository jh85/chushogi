# Why does widening the teacher-642 evaluator give little playing advantage?

Audit the actual epoch-32 networks from the search-budget642 match and the snapshots from their training. Count residual output coefficients before and after integer export. A zero coefficient contributes nothing for any board. Repack each sparse 1,024-channel export into 16 slots when it fits, keeping the first (frozen material) channel and every nonzero residual column and coefficient. Compare exact integer predictions and native validation scores. Measure the material-only error and the best possible value error from the material prior plus any correction inside the registered cap.

Test the role of the training constraint with a fresh matched fit. Use the original expanded teacher-642 corpus and validation games, both widths, the three original seeds, identical initial weights, epoch permutations, Adam, joint loss, 32 epochs and ±284.375 cp correction limit. Change only the rule after an optimizer update that exceeds the L1 budget. The original Euclidean projection subtracts a common threshold from absolute weights and clips at zero. The new rule multiplies every coefficient by radius/norm. The material prior, inference code and export precision stay fixed. The historical control uses the original matching six exports, authenticated against the match manifest.

Before inspecting the intervention, fix epoch 32 and the primary comparison of width-1,024 native teacher-value MAE under the two rules. Secondary measures are the number of nonzero float/integer outputs, contribution concentration, hidden activation clipping, ranking agreement, pooled training and held-out objective, width-16 controls, and float-to-integer prediction changes. Use 10,000 paired whole-game bootstrap resamples (seed 1754200) of the 204 previously used development games, pairing all arms and averaging the three fixed seeds within games. These exploratory offline results inform diagnosis of this training recipe. No match games enter fitting or grading.

From the repository root run:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/chu-research-env/bin/python research/experiments/channel_use642.py
```

Training resumes at saved epochs in the study’s own run directory. The runner checks input identities, verifies every export through native and independent integer inference, and writes summaries in research/results/channel-use642.
