# Iteration 642, 50,000 fitting positions

The frozen AlphaZero teacher is step 128600, SHA-256 `e3650200b807855e6c596c31854b04e97c642833612c47da2f658649f4903c3e`. This is a new width comparison. The source of the labels is the raw side-to-move WDL head. The search target for NNUE is `round(600 × (P(win) − P(loss)))`. Terminal evaluations come from the rules. Iteration 542's frozen 16-unit student is a game generator.

## Design fixed before fitting

- Generate 480 complete games from distinct ten-ply seeded legal openings, starting at seed 864200. Cycle between handcrafted self-play, the existing NNUE versus handcrafted, and iteration 642 versus handcrafted. Alternate the specialist's color on successive games of its source. Both alpha-beta players use depth 2 and QDepth 1. AlphaZero uses two MCTS simulations, batch one, with probes and opening sampling off. This cheap AZ budget diversifies the training corpus. Rules are lishogi with fourfold repetition and a 1,000-ply draw cap, board outcomes first.
- Use 384 games for 50,000 fitting positions, 48 other games for 4,500 validation positions, and 48 further games for 4,500 final prediction checks. Draw roughly equal numbers from each source within each split, round-robin across games, sampling without replacement. Screen across all splits for identical effective signed inputs, including rows that cancel. Replay the saved moves for exact teacher ply and repetition features.
- Fit signed widths 16 and 64 for 12 epochs using Adam, learning rates 0.0003 and 0.001, training seeds 37, 38 and 39, fixed whole-game split and split/order seed 37. Keep each fit's best floating-point validation epoch. For each width choose the learning rate with lowest mean **exported C++ validation MAE** across the three seeds (tie: smaller rate), then the seed with median exported validation MAE at that rate (ties: seed order). Freeze both identifiers before opening the final prediction set or playing matches.
- Compare the two choices on the independent 4,500 positions against the unrounded teacher expected score. Use a paired game bootstrap for the difference in MAE. Also check Python/C++ integer export equivalence, accumulator make/undo and fixed-work search speed.
- Play 16 fresh pairs at each of 24 and 250 ms/move. The same 16 openings recur at both controls, seeds 894200–894215, ten random legal plies and reversed colors. Both engines use one physical CPU core per game, QDepth 2, PVS off and the same 10 ms (24 ms control) or 40 ms (250 ms control) scheduling allowance. Report W/D/L and fixed-sample paired Hoeffding intervals per control. The 250 ms control is primary. There is no resignation threshold or material adjudication. Ordinary board wins, repetitions, cap draws and clock forfeits follow the existing referee. This match compares the two distilled students.

The AZ game generator uses the repository USI player's default internal repetition cutoff at the second occurrence during MCTS lookahead. The independent referee adjudicates actual games at the fourth occurrence. The alpha-beta students use the experiment's fourfold rule in search and in their matches.

## Reproduce or resume

Run the following command from the chushogi checkout on the 16-core Ryzen 9 9955HX.

```sh
make -j3 chushogi-gen chushogi-ab chushogi-az ab-lab ab-tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/chu-research-env/bin/python -u \
  research/experiments/distill642.py /home/ei/Downloads/iter_0642.pt
```

Game logs, row assignments, teacher probabilities, manifests, learning curves, checkpoints and match records are stored under `research/runs/distill642`. Completed games, labelled trajectories and fitted epochs are resumable. Elapsed-time searches can differ between runs.

## Corpus and teacher checks

All 480 openings were distinct. The referee independently replayed all 132,510 plies and confirmed the first terminal ply and result of every game. Generating and partitioning the corpus took 270 seconds. Iteration 642 labelled the 54,500 fitting and validation rows in 128 seconds on 12 physical cores. The independent 4,500 test rows took 40 seconds concurrently on the other four cores. Six WDL spot checks covering both colors and zero, one and two prior occurrences agreed with the deployed AlphaZero player to within 0.000032 in probability. An independent reconstruction of the signed features confirmed 59,000 different effective inputs, including cancellation of opposing rows.

| Game source | Fitting rows | Ply 0–199 | Ply 200–499 | Ply 500+ |
|---|---:|---:|---:|---:|
| Handcrafted self-play | 16,667 | 12,822 | 3,790 | 55 |
| Iteration 542 NNUE vs handcrafted | 16,667 | 12,461 | 4,103 | 103 |
| Iteration 642 AZ vs handcrafted | 16,666 | 12,820 | 3,540 | 306 |

Of the 160 games with the two-simulation AZ generator, 100 ended by repetition and one reached the 1,000-ply cap. The other sources had no repetition or cap draws. Late positions remain sparse across the corpus.

## Fitting and independent prediction

The mean exported validation error across the three seeds was 5.11% and 5.02% for width 16, and 5.57% and 5.18% for width 64, at learning rates 0.0003 and 0.001 respectively. Both selections used 0.001 and the median-validation seed was 37 for both. Each signed 16-unit fit took about 85 seconds and the 64-unit fits took about 4½ minutes, with one core per fit and all 12 fits started together. [All fits, validation curves and frozen identifiers](../results/distill642/selection.json)

| Frozen student | Test expected-score MAE | Estimates outside [0, 1] | Median nodes/s | Median make/eval/undo |
|---|---:|---:|---:|---:|
| Signed 16 | 4.31 percentage points | 0 / 4,500 | 583,614 | 65 ns |
| Signed 64 | 4.51 percentage points | 50 / 4,500 | 554,200 | 151 ns |

Mean absolute error uses the raw teacher expected score and the deployed integer student score, mapped back to expected game points without clipping. A constant 0.5 prediction scored 28.86 percentage points. On the 48 test games the wider model's excess error was 0.20 percentage points, with a 95% paired game-bootstrap interval of 0.08–0.33. All 4,500 positions passed the independent overlap check. The throughput medians use four alternating fixed-depth suites on core 4. The two students visit different trees. Python and C++ integer scores agreed on all 287 export fixtures for each student. Both passed 38,381 fixture make/undo checks. The comparison with the earlier 542 pilot changes the teacher, source positions, number of examples and tuning procedure together. [Test audit](../results/distill642/audit.json) · [Search benchmarks](../results/distill642/bench.json)

## Playing results

Results are from the 16-unit student's perspective. Each control used 16 opening pairs. All 64 games replayed successfully through the referee, and no engine forfeited on time.

| Time per move | Wins | Draws | Losses | Score | Paired 95% interval | Median depth, 16 / 64 |
|---|---:|---:|---:|---:|---:|---:|
| 24 ms | 19 | 7 | 6 | 70.3% | 36.4%–100% | 2 / 2 |
| 250 ms (primary) | 20 | 3 | 9 | 67.2% | 33.2%–100% | 4 / 4 |

The 16-unit export is the leading candidate from this run. It predicted iteration 642 more closely and posted the higher match score at both clocks. Both paired intervals include 50%. The two controls reuse openings, so their game counts are reported separately. Iteration 642 supplied the targets and played in corpus generation. A direct equal-time student–teacher match is a separate experiment. [24 ms games](../results/distill642/match-24.json.gz) · [250 ms games](../results/distill642/match-250.json.gz)

The subsequent direct match used the frozen 16-unit export and fresh openings. Full iteration 642 AlphaZero won 62 of 64 games at 250 ms and 28 of 32 at one second, with the rest drawn. For a further training experiment, increase the fraction of late-game positions and the search budget for the AZ game generator. Across the current training set only 464 of 50,000 positions came from ply 500 onward. [Direct match](teacher-match642.md) · [Corpus audit](../results/distill642/corpus.json)
