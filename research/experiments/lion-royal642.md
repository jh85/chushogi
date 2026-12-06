# Does lion proximity to an enemy royal improve a chu shogi NNUE?

We added one input per lion to the signed 16-unit evaluator and trained a matched control on the same iteration-642 AlphaZero search labels. The comparison has three levels of evidence. Held-out move ordering measures what the model learned, fixed-depth search measures the impact on decisions and speed, and a 250 ms paired match measures playing strength against the control.

## Feature and controls

For each native lion or promoted kirin, take the maximum of the file and rank separations to each surviving enemy king or crown prince. Activate one row for the smallest distance, from 1 through 11. A lion three files and one rank from the nearest royal activates row 3. A side with no surviving enemy royal contributes no distance rows. Each lion counts once, even when two royals are equally close. The two colors share the rows with opposite signs. Blockers, defenses and whether a lion can legally finish a capture are determined by the rules and search. The distance itself is geometric.

The candidate adds 11 rows of 16 signed int16 weights to the 5,800-row network. It uses the existing accumulator and output head. The export grows from 185,640 to 186,002 bytes, including 10 bytes for a versioned header. The material channel in each extra row is frozen at zero, so 165 additional positional weights can learn. `CHUNN004` layout 3 encodes width 16, 5,811 rows and quantization scales 256 and 128. On a changed lion square the engine updates that lion's contribution. On a changed royal square it re-evaluates the nearest target for the opposing lions. The same piece-change callbacks run during construction, make and undo.

Both arms start with the same scores and use the same fixed material and advancement evaluation, ±284.375 cp correction limit, value-plus-ranking objective and 16 Adam epochs (learning rate 0.002, batch size 32 roots, ranking weight 0.1). Both use signed, side-to-move features. The control receives zero padding in the extra input slots during training. Each arm uses seeds 1234200–1234202 and the same three whole-game folds. The frozen fit for the timed and playing comparisons is the first seed trained on all 1,638 training roots. Fitting and exporting all 24 models took 14.14 CPU-core wall seconds in total, excluding verification and the existing teacher-label generation. [Training manifest and file hashes](../results/lion-royal642/config.json) · [Label generation and exclusions](sibling-train642.md)

## Agreement with the teacher

Each pair contains two candidate moves from the same position. Both must have ordinary search values at 64 and 256 simulations, with a gap of at least one expected-score percentage point at 64 and distinct 256-simulation labels. Agreement gives half credit to student ties. Each source game is held out as a unit, and the figures average over the three seeds. The intervals resample whole games 10,000 times and describe uncertainty conditional on these fits. The older pilot, original validation partition and cross-validation games are disjoint. All are development data previously used by the project. [Paired scores, coverage and timings](../results/lion-royal642/summary.json) · [Searched-pilot results](../results/lion-royal642/searched-pilot.json)

| Comparison | Eligible pairs | Control | With distance | Difference in percentage points, paired 95% interval |
|---|---:|---:|---:|---:|
| Out-of-fold static ordering, 815 source games | 1,985 | 49.34% | 50.13% | +0.80 [+0.13, +1.48] |
| Original validation partition, static | 463 | 47.19% | 47.62% | +0.43 [−1.10, +2.01] |
| Earlier pilot, static | 292 | 44.46% | 45.78% | +1.31 [−0.56, +3.52] |
| Earlier pilot, two plies searched from each child | 292 | 67.47% | 68.21% | +0.74 [−0.64, +2.11] |

All three training seeds improved the primary out-of-fold ordering. Mean absolute error on 4,322 ordinary children was 7.055 expected-score percentage points for the control and 7.060 for the candidate. Searching the earlier pilot restored each child's full game history, used QDepth 2 and compared 133 roots from 100 games. Only the sampled alternative moves were ranked.

Of the 4,322 ordinary out-of-fold children, 2,651 have a lion with an opposing royal, 2,421 have a nonzero signed distance vector after cancellation, and just 73 have a lion within two king steps of its target. The signed vectors differ for 474 of 1,985 eligible sibling pairs. As an exploratory check after fitting, we disabled only the 11 distance rows in the trained candidate and re-scored every held-out sibling. On those 474 pairs agreement fell from 50.53% to 47.50%. On the other 1,511 pairs it fell from 50.01% to 49.90%. On all pairs together, the muted candidate scored 49.33%, close to the separately trained control's 49.34%. This localizes most of the measured benefit to moves that actually change the distance input. Close-range tactical examples are sparse in these labels. [Muted-row diagnostic](../results/lion-royal642/muted-rows.json)

## Correctness and search cost

Independent signed-bucket fixtures cover a lion capturing the nearer king and returning to its square while an enemy prince survives, taking both remaining royals in one move, an empty return, kirin and elephant promotion, multiple lions, and equal opposing distance contributions. The compiled suite runs these examples, make/undo and full-refresh comparisons on the fixture corpus, random trajectories, perft and search checks. Every export passed. The independent integer Python encoder and the loaded engine agreed on all 36,864 held-out model/child scores, including children excluded from the ordering metric. [Rule fixtures](../../tests/ab_test.cpp) · [Incremental evaluator](../../src/ab/state.cpp)

On one AMD Ryzen 9 9955HX core, we searched the same 36 development roots at depth 3, QDepth 2, PVS off. Four sweeps per export ran in balanced order. A copy of the control with 11 zero rows performs all distance bookkeeping and produces exactly the same scores, moves, nodes and TT cutoffs. It took a median 3.078 s versus 3.044 s over 2,526,353 nodes, a 1.11% throughput cost. The trained candidate took 3.132 s over 2,574,300 nodes. Its evaluation changes the tree. On 38,381 fixture edges the median make/eval/undo cost increased from 66 to 74 ns with the extra bookkeeping. [Per-sweep measurements and positions](../results/lion-royal642/summary.json)

## Playing pilot

The fixed design uses 48 fresh ten-ply openings, seeds 1294200–1294247, each played with both colors. Both engines use the same frozen binary, 250 ms per move, a 40 ms forfeit grace period, QDepth 2, Advance 2, PVS off and FastQLeaf off. Twelve games can run concurrently on separate physical cores (CPU 4–15) of one Ryzen 9 9955HX with one thread per engine, operating-system available memory and CPU inference. The referee uses lishogi board endings, then fourfold repetition or a 1,000-ply draw. A timeout or resignation loses. The protocol has no evaluation-based adjudication. The 95% interval resamples whole opening pairs 50,000 times, seed 1304200, at the fixed 96-game endpoint. [Frozen openings, binaries and networks](../results/lion-royal642/match/config.json)

The distance candidate won 39, drew 9 and lost 48, scoring **45.31%** with a paired 95% interval of **34.90%–55.73%**. It outscored the control on 15 opening pairs, split 14 and trailed on 19. Both engines reached median depth three. The candidate averaged 777,588 nodes/s over 1.203 hours of decision time and the control averaged 783,436 nodes/s over 1.203 hours. All 96 games passed two referee replays, with zero time forfeits. Six draws came from repetition and three from the ply limit. A separate tally of the archive reproduced the opening assignments, score and paired interval. [Match summary](../results/lion-royal642/match/summary.json) · [Complete games and search traces](../results/lion-royal642/match/games.json.gz)

Keep the signed control as the playing baseline. The distance rows account for a small improvement in predicting the teacher's sampled preferences. The control scored higher head-to-head, and this opening sample leaves room for either engine to be stronger. The match estimates the performance of one preselected fit per design at one clock. A useful follow-up is to label more positions from distinct games where a lion approaches a defended royal, including cases with a surviving second royal. Hold out complete games and test whether the feature helps select legal attacking or defensive continuations before another scored match.

## Reproduce

Run from the chushogi checkout with the existing frozen [searched labels](sibling-train642.md), [earlier pilot](sibling-pilot642.md) and [width/cap match material](width-cap642.md). The first command builds the engine in the experiment directory, trains the fold and full models, runs correctness checks and benchmarks. Completed fits can be resumed. The opening generator checks previous opening suites and distillation positions for overlap. The match runner resumes from completed games. Timed matches may vary with machine load and scheduling.

```sh
nice -n 10 taskset -c 4 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/chu-research-env/bin/python research/experiments/lion_royal642.py
nice -n 10 taskset -c 2 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/chu-research-env/bin/python research/diagnostics/lion_royal_search642.py
nice -n 10 taskset -c 2 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/chu-research-env/bin/python research/diagnostics/lion_royal_ablation642.py
nice -n 10 taskset -c 4-15 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/chu-research-env/bin/python research/experiments/lion_royal_match642.py
/tmp/chu-research-env/bin/python research/experiments/lion_royal_match642.py --status
```

To use the candidate with the experimental build from the repository root, start `research/runs/lion-royal642/build/chushogi-ab` and send `setoption name EvalFile value research/results/lion-royal642/distance.nnue`. Both trained networks and their SHA-256 identifiers are included in the results. [Candidate](../results/lion-royal642/distance.nnue) · [Control](../results/lion-royal642/control.nnue)
