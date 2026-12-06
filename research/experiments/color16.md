# Color-separated versus signed inputs at width 16

The color-separated network led at 24 ms and the signed pilot led at 250 ms.
Both paired intervals include 50%. The 128 games establish that the candidate
is playable under the same search but leave the strength ordering unresolved.

| Time per move | Color wins | Draws | Signed wins | Color score | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| 24 ms | 25 | 22 | 17 | 56.25% | 32.2–80.3% |
| 250 ms | 24 | 12 | 28 | 46.88% | 22.9–70.9% |

Both networks completed median depth two at 24 ms and three at 250 ms.
Neither forfeited on time. At 24 ms, eight games reached the ply cap and
14 repeated. At 250 ms, 11 reached the cap and one repeated. All games
were replayed through both the current referee and the pre-change referee,
and each opening was regenerated from its assigned seed.
Aggregate decision time was 0.20 hours and 2.00 hours
respectively. The next evaluator comparison should repeat training across
seeds and use fresh opening pairs before selecting a replacement.
[Frozen design](../results/color16/design.json),
[summaries](../results/color16/results.json),
[24 ms games](../results/color16/24.json.gz) and
[250 ms games](../results/color16/250.json.gz).

## Fixed design

Use the original pilot dataset (480 games, seeds 2100–2579, depth 1 and
QDepth 1 handcrafted scores) and seed 37. Keep the 80/20 whole-game split,
Adam schedule, minibatches, 12 epochs, validation selection and output scale
fixed. Retrain the signed control and require a byte-identical copy of
pilot.nnue. Initialize the candidate's extra opponent piece-square rows by
copying the original rows. Both models then start with the same function.
Each candidate piece-square row is specific to friend or opponent, relative
to the player whose evaluation is being computed. Shared role counts and
rule flags keep the original meanings. Use the existing 191-position
depth-two audit as a secondary development diagnostic.

Play the exported candidate against pilot.nnue using the same executable,
one thread per player, QDepth 2, PVS off. Play 32 opening pairs per control
at 24 and 250 ms per move, with equal hard-deadline allowances of 10 and
40 ms respectively. Use one initial board and 31 ten-ply openings (base
seed 535000), the same openings at both controls, both colors on the same core.
The referee uses the lishogi rules, fourfold repetition and the 1000-ply
cap. Time forfeits count. Use up to eight concurrent games pinned to physical
cores 0,2,4,6,8,10,12,14 on the Ryzen 9 9955HX, shared system RAM and no
GPU. Finish the fixed sample and report individual 95% Hoeffding intervals
over opening-pair means. These compare two specific trained networks.

Before timing games, verify Python/C++ export agreement, incremental versus
full refresh across all fixture edges and nested undo, the mirrored opening
example, and the legacy format. Measure CPU training time, make/eval/undo
cost and fixed-depth search throughput separately from the match clocks.

## Model and verification

The 39 signed role-count rows, original 5,616 piece-square rows, 144
last-lion-capture square rows and tempo row retain their indices. The new
5,616 rows encode opposing pieces from the perspective being evaluated.
Orient each square by the piece owner's rank direction and apply a positive
sign to friendly pieces and a negative sign to enemies. Maintain one 16×int32
accumulator for each player's perspective and read the side-to-move one.
Make and undo update both perspectives from the same changed squares, turn
and lion state. The signed evaluator uses its original single accumulator.

The color export contains 11,416 input rows, 16 hidden units and a scalar
linear head (182,672 weights). The header is the eight-byte magic CHUNN002
followed by five little-endian uint16 values specifying the feature set (2),
hidden width (16), row count (11,416), input-weight scale (256) and output
scale (128). The payload is signed little-endian int16, input rows first
and the 16 output weights last. The file occupies 365,362 bytes. The signed
pilot uses CHUNN001 and occupies 185,640 bytes.

The signed refit reproduced the frozen pilot SHA-256
`8c3c3ab596ada828935c7817676c6134890b448f000f8221411799f8d23b87bb`.
The candidate SHA-256 is
`7f3b37a0dcc5d8bbae2d5280ede45e44612d934980914b4ffc97ea551d2e7d87`.
Regenerating all 480 trajectories and resuming training from epoch five
through epoch twelve reproduced that candidate byte for byte.
Both passed 38,381 fixture-edge round trips, seeded nested trajectories
and Python/C++ export checks on all 287 SFEN fixtures. Duplicating the old
weights into both banks preserved the signed score on every fixture.
Swapping colors, rank orientation, turn and rule-square preserved the new
side-to-move score. Corrupting each header field produced a load error.

On the 31 distinct boards from the signed opening-collision diagnostic,
the candidate has 31 distinct inputs and 24 distinct integer scores. The
signed network has one input and one score. For startpos and after
`4h4g 4e4f`, the signed scores were +61 and +61 centipawns. The color
scores were +56 and +67.

| Measurement | Signed 16 | Color-separated 16 |
|---|---:|---:|
| One-core training time | 20.11 s | 18.88 s |
| Validation MAE on 3,387 positions, shallow teacher | 4.170 pawns | 4.162 pawns |
| Development audit MAE on 191 positions, deeper teacher | 3.753 pawns | 3.757 pawns |
| Median make/eval/undo | 60 ns | 82 ns |
| Median copy/apply/full-refresh/eval | 556 ns | 749 ns |
| Fixed-depth search nodes/s | 571,434 | 564,563 |
| Median time to complete the fixed-depth suite | 349 ms | 358 ms |

Training times are single observations. Search and evaluation timings are
medians over eight alternating runs on CPU 4. Search used fixtures 9–20,
depth 3 and QDepth 1. Both fits used 14,229 training positions. The audit
was previously inspected and serves as a development diagnostic.
[Training manifests and metrics](../results/color16/training.json) and
[raw benchmark repetitions](../results/color16/bench.json).

## Reproduction

Run from the chushogi root with the CPU NumPy environment from the engine
guide. A new directory avoids mixing earlier experiment manifests with a new
engine build. To use the candidate interactively, set the engine's USI
`EvalFile` option to `research/models/color16.nnue`.

```sh
make -j3 chushogi-gen chushogi-ab ab-lab ab-tests
PY=/tmp/chu-research-env/bin/python
RUN=research/runs/color16-reproduction
python3 research/data.py "$RUN/data" --games 480 --seed 2100 --workers 4
for kind in signed color; do
  OPENBLAS_NUM_THREADS=1 taskset -c 4 "$PY" research/train.py "$RUN/data" "$RUN/$kind" --seed 37 --epochs 12 --features "$kind"
done
cmp "$RUN/signed/best.nnue" research/models/pilot.nnue
cmp "$RUN/color/best.nnue" research/models/color16.nnue
make ab-test
python3 tests/ab_color_test.py
for net in pilot color16; do "$PY" tests/ab_export_test.py "research/models/$net.nnue"; done
"$PY" research/diagnostics/mirrored_openings.py --compare
python3 research/data.py "$RUN/audit64" --games 64 --seed 39000 --workers 4
"$PY" research/diagnostics/labels.py "$RUN/data" "$RUN/audit64" "$RUN/audit"
OPENBLAS_NUM_THREADS=1 "$PY" research/experiments/color16_bench.py "$RUN/audit" "$RUN/bench.json"
python3 research/experiments/color16_match.py "$RUN/match"
```

The match command resumes at finished games and replays each completed
control. Wall-clock searches can complete different depths on a rerun.

## Training-seed replication

Five fresh paired fits used training seeds 38–42 with the same game split as
seed 37. Within each pair both architectures received the same training rows
and minibatch order. Across pairs only the initialization and minibatch order
changed. Each fit ran for 12 epochs with the existing validation selection.
The 191-position audit remains a previously inspected development set. The
ten model identifiers and per-seed errors are in the [seed results](../results/color16/seeds.json).

To repeat the fits after producing the data above:

```sh
for seed in 38 39 40 41 42; do
  for kind in signed color; do
    OPENBLAS_NUM_THREADS=1 "$PY" research/train.py "$RUN/data" "$RUN/seeds/$seed/$kind" \
      --features "$kind" --epochs 12 --seed "$seed" --split-seed 37
  done
done
```

| Mean absolute error over five training seeds (pawns) | Signed | Color | Pairs favoring color |
|---|---:|---:|---:|
| Validation, 3,387 positions with shallow labels | 4.175 | 4.161 | 5/5 |
| Separate audit, 191 positions with deeper labels | 3.758 | 3.775 | 1/5 |

The audit changes both the positions and the teacher depth. These ten
independently exported models are candidates for a playing-strength test.
A proposed fixed sample at 250 ms is 185 fresh distinct openings, assigning
37 to each seed pair and reversing colors on every opening. That gives 370
games and a paired 95% Hoeffding half-width of ten percentage points for the
equal-weight mean of these five fixed model pairings, assuming independent
openings. The prior 250 ms match implies about 11.6 aggregate decision-hours.
