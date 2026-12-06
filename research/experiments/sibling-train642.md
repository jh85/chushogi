# Training a bounded NNUE correction on 2,048 positions

This experiment tests whether fitting to AlphaZero's searched child scores, with or without a sibling-ranking loss, improves the 16-unit material-prior NNUE. The engine, evaluator format, material channel and maximum correction are fixed. The playing opponent is the existing material-prior 642 export. [Completed 256-root pilot](sibling-pilot642.md)

## Data and hardware

The source generator played 1,024 new complete games, seeds 1144200–1145223, with ten random legal opening plies followed by handcrafted depth-2 self-play at QDepth 1. The games took 331.12 seconds and produced 298,890 plies and 41,690 snapshots. We apply lishogi rules, fourfold repetition and a 1,000-ply cap. The frozen teacher is iter_0642.pt, SHA-256 `e3650200b807855e6c596c31854b04e97c642833612c47da2f658649f4903c3e`. Four low-priority single-threaded CPU lanes use physical cores 4–7 on the Ryzen 9 9955HX. The tournament client uses a separate core. [Configuration and source hashes](../results/sibling-train642/config.json)

Complete source games were assigned by a seeded shuffle before labels were available. The training pool has 819 games and the validation pool has 205. The table gives the exact number of roots selected. Each root has three distinct child boards. The pilot's full-history 64- and 256-simulation protocol is reused, including immediate-win checks. Referee and proof-flagged results are retained in the archive.

| Source plies | Training roots | Validation roots |
|---|---:|---:|
| 10–99 | 546 | 137 |
| 100–249 | 546 | 137 |
| 250–499 | 476 | 118 |
| 500–999 | 70 | 18 |
| Total | 1,638 | 410 |

The fixed sample draws from 815 training games and 204 validation games. Late positions represent 441 training games and 106 validation games. [Frozen list of roots](../results/sibling-train642/roots/config.json)

The sampler balances the number of roots per game within each phase and protects the pilot roots and children, referee fixtures, previous evaluation positions, and 240 fresh ten-ply match openings. It screens effective signed NNUE inputs for each candidate root and every legal successor. A game and its siblings appear on only one side of the split. The trainer checks cross-split overlap again on the actual labeled children. [Labeling driver](sibling_train642.py) · [Reserved match openings](../results/sibling-train642/openings/config.json)

## Fitting and choosing an export

Both arms initialize from material-prior 642. The first feature column and all 16 output weights stay fixed. We fit the 15 nonlinear feature columns. This preserves the full ±142.1875 cp correction bound, accumulated on top of material and advancement, and the same scalar integer evaluator. Both fits use Adam at 0.002 for 16 fixed epochs with identical batches of 32 roots and seed 1164200. Each epoch saves an atomic optimizer checkpoint. Training uses one CPU thread on core 4.

- **Value** fits the 256-simulation expected points for the original mover. A logistic temperature fitted to the incumbent on training games converts centipawns to expected points. Both arms use this same temperature and binary cross-entropy with soft searched targets.
- **Value plus ranking** adds a sibling pairwise logistic loss at 100 cp scale and weight 0.1. The 256-simulation search gives the preferred move. A 64-simulation gap below one percentage point reduces the pair's weight proportionally. Disputed directions get a further factor of 0.25. Ties at 256 carry zero ranking weight.

Both objectives use the same ordinary searched children. The driver excludes board or history endings, referee one-ply losses, teacher-reported mate, and teacher flags that all root moves lose at either budget. On validation games the primary metric is integer-export ordering agreement with 256 simulations on pairs at least one percentage point apart at 64. It includes budget reversals, awards half credit for evaluator ties, and omits tied teacher targets. The tie-breaker is lower ordinary-child mean absolute expected-points error, then the value-only arm. Each model's ordering difference from the incumbent has a descriptive 95% bootstrap interval resampling complete validation games. Both fits also undergo Python/C++ export and incremental make/undo checks. A depth-2 benchmark runs on 32 common validation roots. [Trainer and evaluation](sibling_fit642.py)

## Playing test

The better of the two fitted exports on the prespecified validation criterion plays the incumbent, including when both fits score below it on validation. That allows the independent playing test to check whether the offline measure predicted the outcome. Freeze 240 new ten-ply openings with seeds 1154200–1154439 and play each in both colors. Both players use 250 ms per move, 40 ms clock grace, one thread, QDepth 2, PVS off and FastQLeaf off. Count time losses and resignations. Referee results take precedence over fourfold repetition and the 1,000-ply draw. All 480 games are required and replayed before publication. Report wins, draws, losses, score and a two-sided 95% percentile interval from 50,000 resamples of complete opening pairs (seed 1174200). The pilot implies roughly two hours of labeling. The earlier 480-game match at this clock used about ten combined decision-hours, or roughly another 2½ hours on four cores if game lengths are comparable. [Match driver](sibling_match642.py)

## Run, resume and inspect

From the chushogi checkout, the same command resumes missing work. The detached production session is named `chu-sibling642-training`. A pipeline lock prevents concurrent invocations. Complete source games, labeled roots, training epochs, and match games are checkpointed separately.

```sh
nice -n 15 taskset -c 4-7 bash research/experiments/run_sibling_train642.sh
/tmp/chu-research-env/bin/python research/experiments/sibling_train642.py --status
tail research/runs/sibling-train642/pipeline.log
```

The label archive and the overall and per-split summaries are written under `research/results/sibling-train642`. The two exports, validation results and training costs are written under `training/`. The replayed games, score interval and final comparison are written under `match/`. The 256-root pilot is development material and stays outside the larger training and validation sets.
