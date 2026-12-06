# Experiment log

## Fixed local pilot design

Before the first evaluator match, freeze the exported 16-unit network
8c3c3ab596ada828935c7817676c6134890b448f000f8221411799f8d23b87bb.
Use eight opening pairs per control, pair zero from startpos and seven with
ten uniform legal plies. Reverse colors. Seeds start at 80000. Request 8
and 24 ms per move with an equal 10 ms transport/scheduling allowance.
Use one CPU, no GPU, QDepth 2, PVS off, Advance 2. Finish every scheduled
game. Inspect results once per complete run. These are small throughput and
strength pilots. Each interval covers its own control. Sample tuning and PVS
openings separately. No post-hoc selection of an evaluator or parameter from
the final opening set.

## Independent evaluator comparison design

After the pilot, freeze the single-thread full-width configuration at Advance 2,
QDepth 2 and PVS off for both evaluators. Use **16 pairs per control** with new
opening seeds starting at 120000, 8 and 24 ms plus 10 ms hard-deadline
allowance, CPU 0. The new build counts the root terminal probes in node totals,
starts its clock before clearing the TT, and offers optional root parallelism.
Keep the pilot as a separate experiment. Based on the pilot, budget about
six minutes of serial play. Report both controls and their individual
fixed-sample paired intervals regardless of outcome.

## Environment and rules

All reported matches used the C++ lishogi referee, four occurrences for a
draw, a 1000-ply cap and automatic board outcomes before history draws.
Hardware was an AMD Ryzen 9 9955HX, 16 physical cores with SMT, 90 GiB of
OS-visible RAM, and no GPU allocated. Serial matches pinned both players
and the referee to logical CPU 0, with one search thread each. For the AZ
smoke run, its CPU inference server shared the same core. There was no
per-engine memory limit. The initial evaluator and tuning experiments ran serially. The later
iteration-542 study pinned concurrent matches to separate physical cores.
Clocked experiments include ordinary scheduler noise.

Build used GCC 15.2.0, C++17 and `-O2 -Wall -Wextra`. The base repository
revision was `ea6f874e5cad3ba8ccaf08bd2268a0f4e5a5481d`. The final matched
player binary hash was `285ee2cdc5bd1190b7c0c5cc2e487ed5d13cec0a7031d79f282fa914a42df0bb`.
The final manifest fingerprints the local source additions as well.
The archived records carry the individual executable and model identifiers.
See [the game records](results/matches.json.gz) and [the summaries](results/matches.json).

## Move generation and rule state

At the original revision all 46 lishogi rule tests and 289 perft checks
passed. The fixture branching factor ranged from 7 to 251 moves with a
median of 130. Initial branching was 36. In a gprof sample of complete
single-thread search on fixtures 9–35, the generator consumed 62.5% of
sampled CPU time and integer destination vectors grew 11.5 million times.
Emitting ordinary moves directly and keeping only the direct destinations
needed for lion-power moves removed those intermediate allocations.

On depth-two perft across the 287 SFEN fixtures, both builds produced
5,264,233 leaves. The observed rates were 76.13 and 117.55 million leaves/s.
On fixtures 9–20 at depth 2, QDepth 1, full search fell from 120.76 to
89.09 ms for the same 47,009 search nodes, root choices and scores.
These were individual before/after wall timings. This measured change was
retained. Further generator work should be measured against complete search.

All 8,688 ordered legal lists in the tracked historical trajectories matched
the frozen generator. All 114 JCSA cases still passed. The reversible state
and NNUE tests verified 38,381 outgoing fixture moves and 20 seeded nested
trajectories. AddressSanitizer and UndefinedBehaviorSanitizer passed that
suite. The 21 crafted status cases passed. The existing status test's
additional check requires the external historical 1000-ply draw record,
which was absent here. The new cap test and the adjudicated match records
exercise that rule locally.

## Baseline and bounded win search

The exact shallow minimax oracle agreed at depths 1 and 2 with PVS on/off
and one/three search threads. Search distinguished an already finished game,
a one-move win by quiet promotion, and a last-royal loss including a
two-royal double capture. In the rook fixture, depth-one QDepth 0 took the
pawn on 6f. QDepth 1 saw the 4d bishop's recapture and kept the rook.
The defender can take the unprotected gold in the checking-move fixture
and draw. The bounded solver separately returned a proof, a depth-limited
negative, and an unknown on budget exhaustion. Protocol tests exercised
immediate stop, timed return, id echo, incremental histories and fourfold
repetition. Existing AZ backup, root-safety and repetition-guard C++ suites
also passed.

## NNUE training and evaluation cost

Data generation produced 18,062 labelled positions from 480 independent
trajectories in a measured reproduction of 2.58 wall seconds (19.69 user
CPU seconds across eight workers). Median sampled move number was 146 and
535 rows were at move number 500 or later. The targets came from a depth-one
handcrafted search plus one tactical ply. Filtering and deduplication left
14,229 training and 3,387 validation examples. The twelve-epoch CPU fit took
18.48 wall seconds, 18.32 user CPU seconds, using one core. A five-epoch
checkpoint resumed to epoch twelve reproduced the original exported network
byte for byte.

Held-out MAE against that teacher was 4.148 pawns for the raw handcrafted
evaluation, 4.169 for the selected float NNUE and 4.170 for its quantized
export (before integer-centipawn rounding). Training MAEs were 4.087 and
3.961 for handcrafted and exported NNUE. The small training gain did not
carry through to aggregate validation. Python integer and C++ scores agreed
exactly on all 287 fixtures. Across 38,381 legal fixture edges, the measured
cost of make/eval/undo was 60 ns per move. Copy/apply/full-state-refresh/eval
cost 540 ns. These include position bookkeeping as well as NNUE updates.
See [training metrics and configuration](results/nnue.json).

On 64 additional trajectories starting at seed 39000, sample up to 64 unique
positions per ply band after excluding the training dataset's feature vectors.
A separate depth-two, QDepth-two handcrafted search supplied the labels.
The audit uses SFEN roots with unknown prior history and excludes mate-band
scores. Mean absolute errors in pawns were as follows.

| Ply band | Finite labels | Handcrafted static | NNUE static | Shallow searched teacher |
|---|---:|---:|---:|---:|
| 0–99 | 64 | 3.846 | 3.900 | 2.210 |
| 100–249 | 64 | 4.176 | 4.042 | 1.838 |
| 250+ | 63 | 3.249 | 3.311 | 1.609 |

The shallow search targets themselves differed materially from the deeper
teacher. Neither static evaluator had a consistent advantage across phases.
The experiment does not isolate the effects of capacity and signed feature
cancellation. A higher-value training ablation would hold trajectories and
the network fixed, relabel with deeper searches, then evaluate on disjoint
games before changing the architecture.

```sh
python3 research/data.py research/runs/audit64 --games 64 --seed 39000 --workers 8
/tmp/chu-research-env/bin/python research/diagnostics/labels.py \
  research/runs/data480 research/runs/audit64 research/runs/heldout-audit
```

## Search experiments and tuning

Five repetitions of fixtures 9–20 at depth 3 and QDepth 1 gave the following
medians. Threads 1/2/4 were confined to CPUs 4–7. Each helper has a private
TT and accumulator. Parallel scheduling can change node counts. RSS is the
highest observed process peak across repetitions. All handcrafted variants
returned identical root scores on every position. See [the raw search rows
and benchmark configuration](results/search.json).

| Configuration | Time (s) | Nodes | Nodes/s | Peak RSS (KiB) |
|---|---:|---:|---:|---:|
| Handcrafted, one thread | 0.339 | 195891 | 578349 | 8224 |
| PVS, one thread | 0.330 | 192606 | 582817 | 8224 |
| NNUE, one thread | 0.347 | 199154 | 574477 | 8224 |
| Handcrafted, two threads | 0.237 | 226018 | 952016 | 16624 |
| Handcrafted, four threads | 0.152 | 240898 | 1587122 | 24744 |

PVS reduced wall time by about 2.4%. At 12 ms it scored 8 wins, 1 draw
and 3 losses over six opening pairs against full-window search, 70.8%
with a paired 95% interval of 15.4–100%. Keep it available as an option.
The full-window configuration remains the diagnostic and evaluator-match
baseline. Four-thread search was 2.22× faster at this depth. Thread setup,
extra nodes and private tables consumed some of the gain. Parallel strength
at longer time controls remains unmeasured. No evidence here supports
adding null-move pruning or borrowing chess reduction thresholds.

Three SPSA iterations, one color-reversed pair per update, proposed
Advance 1. Resuming returned the same state without replaying completed
games. In six independent validation pairs the candidate scored 3–0–9
(25.0%, interval 0–80.4%). Keep Advance 2. The example tests the tuning
machinery and gives no evidence for accepting its proposed value.
See [the perturbations, scores and updates](results/spsa.json).

## Playing strength

Wins, draws and losses below are from the NNUE player's perspective. Both
evaluators used the same search. Each 95% interval is computed on opening
pairs and applies to that control alone. The final pairs use separate seeds
from model selection, PVS and SPSA. Paired colors reuse openings, and each
control includes the initial position. All games in the table ended through
a referee rule.

| Run | Requested time + allowance | Pairs | W–D–L | Score | Paired 95% interval |
|---|---|---:|---|---:|---:|
| Pilot | 8 + 10 ms | 8 | 7–3–6 | 53.1% | 5.1–100% |
| Pilot | 24 + 10 ms | 8 | 6–0–10 | 37.5% | 0–85.5% |
| Independent | 8 + 10 ms | 16 | 20–5–7 | 70.3% | 36.4–100% |
| Independent | 24 + 10 ms | 16 | 12–2–18 | 40.6% | 6.7–74.6% |

The two independent runs took 77.1 and 241.4 real seconds. Median completed
depth was two for both evaluators at both controls. At 24 ms the handcrafted
player completed depth three or deeper on 2,012 moves, and NNUE did so on
1,571. Twelve NNUE moves and two handcrafted moves used the depth-zero
fallback in the 8 ms independent run. The table gives an observed advantage
to NNUE at the shorter control and handcrafted at the longer control. Both
intervals include 50%. There is no established overall winner between these
evaluators.

### AlphaZero integration

The checkout and its Git object history did not supply the project's trained
AlphaZero checkpoint. The checkout does include the AZ player, replay writer,
trainer and PyTorch evaluation server. A separately named pipeline smoke
test used eight new games from random-leaf MCTS (24 simulations, batch 4,
seed 31000), then 32 AdamW steps on 564 positions. The CPU fit took 5.59 s
on CPUs 4–7. That checkpoint is identified by SHA-256
`ad570588e2cc0d5beea3a4292471fb2a0f65471e60423265b01936ec4dc91e3d`.
NNUE won all four games at 30 ms plus 30 ms allowance on CPU 0, two
opening pairs, interval 4.0–100%. Median AZ root visits were two.
The four games establish protocol, inference and adjudication compatibility.
At this stage the project's trained checkpoint had not yet been supplied.

```sh
mkdir -p research/runs/az-smoke
printf '%s\n' 'selfplay --games 8 --sims 24 --batch 4 --seed 31000 --mate-nodes 0 --probe-depth 0 --out research/runs/az-smoke/games --eval random' quit | ./chushogi-az
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 taskset -c 4-7 /tmp/chu-research-env/bin/python az/train.py \
  --games-dirs research/runs/az-smoke/games --out research/runs/az-smoke/smoke.pt \
  --seed 31009 --steps 32 --batch 8 --warmup-steps 2 --value-target z --log-every 8
/tmp/chu-research-env/bin/python research/match.py research/runs/az-wire \
  --a research/models/pilot.nnue --b az --checkpoint research/runs/az-smoke/smoke.pt \
  --ms 30 --grace 30 --pairs 2 --seed 99100 --cpu 0
python3 tests/ab_replay.py research/results/matches.json.gz
```

## Trained AlphaZero checkpoint

The user subsequently supplied iteration 542. Its file hash, training metadata,
prespecified sample size, rule settings, hardware allocation, and reproduction
command are in [the frozen protocol](experiments/iter0542.md).
[Calibration timings](results/iter0542/calibration.json) use separate openings.

At 250 ms, alpha-beta with NNUE scored 22 wins, 26 draws and 16 losses
against iteration 542 (54.7%, individual paired 95% interval 30.7–78.7%).
All 64 games replayed. Of these, 22 ended at the 1000-ply cap and none by clock forfeit.
Median AZ root visits were 15 per decision. The interval includes 50%.
[250 ms game records](results/iter0542/nnue-250.json.gz).

At 1000 ms, alpha-beta with NNUE scored 19 wins, 17 draws and 28 losses
(43.0%, individual paired 95% interval 19.0–67.0%). AlphaZero led on score
at this control. Median AZ visits increased to 62 and median completed
alpha-beta depth increased from three to four. Thirteen games reached the
ply cap. All 64 replayed successfully and there were zero time forfeits.
NNUE's observed lead at 250 ms and AlphaZero's lead at 1000 ms both carry
uncertainty spanning an even score.
[1000 ms game records](results/iter0542/nnue-1000.json.gz).

With the same search, clocks, openings and AlphaZero checkpoint, handcrafted
alpha-beta scored 20–11–33 (39.8%) at 250 ms and 26–7–31 (46.1%) at 1000 ms.
AlphaZero forfeited on the clock once, at the longer control against
handcrafted. All other games finished under referee rules. The 1000-ply
cap accounted for 35 of 43 NNUE draws and 11 of 18 handcrafted draws.
The two direct evaluator matches and the comparisons with the shared
opponent show no consistent NNUE advantage across controls.

The 256 scheduled games took 3 h 48 min of elapsed time and 25.68 aggregate
decision-hours. The pre-change referee at `ea6f874` replayed every move of
all 256 games and the two excluded calibration games. Replay checked the
first terminal position and the recorded result. The clock forfeit comes
from the live harness. The [full report](results/iter0542/REPORT.md)
includes intervals, search depths, MCTS visits, capped board material,
and the estimated cost of an independent replication. For an evaluator
development experiment, keep the 16-unit architecture and search fixed,
change only the training targets, and select the new weights on separate
trajectories before testing on fresh openings.

## Training labels and mirrored positions

The signed input adds a Sente piece and subtracts the same Gote role on a
rank-mirrored square. The referee supplied all legal first moves and all legal
mirrored replies. Thirty distinct resulting boards have the same effective
input as the initial position, including tempo and the lion flag. For example,
the exported pilot evaluates startpos and `4h4g 4e4f` at +61 centipawns each.
Depth-two handcrafted search with two tactical plies scored the boards at
0 and +148, respectively. This is a structural limitation of the static
features. The downstream search can still distinguish the boards.

For a controlled label comparison, reuse the 480 training trajectories and
score each saved SFEN twice with handcrafted search. Both teachers start
from the SFEN with no prior repetition history. Both fits use the same
whole-game split, exclude any row in the mate band at either depth, and
share initialization, shuffling and the original 16-unit architecture.
Only the training labels differ. Both fits select an epoch using the same
depth-two validation labels. The previously inspected 191-position audit,
from an additional 64 trajectories, is a development set. All errors below
are mean absolute errors in pawns against the depth-two teacher.

| Training label | Training positions | Validation (3,386 positions) | Separate phase-balanced audit (191) |
|---|---:|---:|---:|
| Depth 1 + QDepth 1 | 14,221 | 4.049 | 3.784 |
| Depth 2 + QDepth 2 | 14,221 | 3.944 | 3.800 |

Both exported networks agreed with integer Python evaluation on all 287
fixtures. This comparison used one training seed (37) and 12 epochs.
The estimates give mixed evidence for the effect of changing the teacher.
The [results and hashes](results/teacher-labels.json) identify both exports.

The development match used eight fresh ten-ply openings with reversed colors,
seed 411500, one CPU core and identical 24 ms clocks with 10 ms grace. Both
players used QDepth 2, PVS off. The deeper-label network scored 1 win,
10 draws and 5 losses (37.5%, paired 95% Hoeffding interval 0–85.5%).
Seven draws reached the 1000-ply cap and three repeated. All 16 games replayed
and neither side lost on time. The result gives no basis for replacing the
frozen model or inferring that deeper teachers hurt playing strength.
[Replayable games](results/teacher-labels-match.json.gz).

To reproduce from the existing engine and training environment, run the
following from the repository root. `labels.py` builds the independent audit
from depth-two search. The relabeling run resumes at whole trajectories, and
the trainer resumes at epoch boundaries.

```sh
PY=/tmp/chu-research-env/bin/python
WORK=research/runs/teacher-reproduction
python3 research/data.py "$WORK/data480" --games 480 --seed 2100 --workers 4
python3 research/data.py "$WORK/audit64" --games 64 --seed 39000 --workers 4
"$PY" research/diagnostics/labels.py "$WORK/data480" "$WORK/audit64" "$WORK/heldout"
"$PY" research/diagnostics/mirrored_openings.py
OUT="$WORK/fit"
OPENBLAS_NUM_THREADS=1 taskset -c 2,4,6,8 "$PY" research/experiments/teacher_labels.py "$WORK/data480" "$WORK/heldout" "$OUT"
for depth in 1 2; do "$PY" tests/ab_export_test.py "$OUT/net-d$depth/best.nnue"; done
python3 research/match.py "$OUT/match24" --a "$OUT/net-d2/best.nnue" --b "$OUT/net-d1/best.nnue" \
  --pairs 8 --all-openings --seed 411500 --ms 24 --grace 10 --cpu 0
```

For a feature comparison, keep the search and labels fixed and give friendly
and enemy piece-square features distinct trainable rows. At width 16, retaining
the current role and flag rows would grow the export from 185,640 to 365,352
bytes. Track the architecture, feature orientation and integer scaling in the
model header and run manifest. Run incremental, full-refresh and export checks
before benchmarking or matching each candidate.

The trainer references illustrate different parts of this workflow. Bullet
shows a non-chess record adapter, Stockfish documents sparse network training
and serialization, BulletOu targets multiple shogi feature families, and
tatara makes feature choice and network shape independently configurable.
[Bullet at 5d70177](https://github.com/jw1912/bullet/blob/5d70177680437b7c0ddf958bd4722d95afa78b0c/examples/ataxx.rs),
[nnue-pytorch at aa7f481](https://github.com/official-stockfish/nnue-pytorch/tree/aa7f4818b42fdc0230f0f85e54046fb34085f348),
[BulletOu at df9fea0](https://github.com/yaneurao/BulletOu/tree/df9fea0feb6a4ef7bf51d42e47cc471303feac62),
[tatara at 321d113](https://github.com/SH11235/tatara/tree/321d1136aa22cc27963246362a9cf85ed12caa29).

## Color-separated 16-unit NNUE

The trained candidate assigns distinct inputs to all 31 previously colliding
opening boards. On the 3,387-position validation set, mean absolute error fell
from 4.170 to 4.162 pawns. On the separate 191-position deeper-label audit it
rose from 3.753 to 3.757. Dual-perspective updates reduced fixed-depth search
throughput by about 1.2%. With equal clocks and opposite colors, the candidate
scored 25–22–17 at 24 ms and 24–12–28 at 250 ms against the signed pilot.
The individual paired intervals span 50%. Both trained networks are available
for further experiments. [Design, models, diagnostics and game records](experiments/color16.md).

## Iteration 642 value distillation

The CPU run fit 16- and 64-unit signed students on 50,000 distinct positions from three game sources, using three seeds and two learning rates per width. On 4,500 independent positions from 48 games, the 16-unit student had 4.31 percentage points of expected-score error and the 64-unit student had 4.51. The smaller student scored 67.2% head-to-head at the primary 250 ms control and 70.3% at 24 ms. Each control had 16 reversed-color opening pairs, with paired intervals spanning 50%. [Design, reproduction commands and complete results](experiments/distill642.md)

## Iteration 642 student versus full AlphaZero

The frozen 16-unit student scored 0 wins, 2 draws and 62 losses at 250 ms per move and 0 wins, 4 draws and 28 losses at one second on the Ryzen 9 9955HX. Scores of 1.6% and 6.3% had paired 95% intervals of 0.0–25.6% and 0.0–40.2%, respectively. All 96 games replayed successfully and neither player forfeited. Under both clocks the iteration 642 AlphaZero player was stronger on one CPU core per game. [Configuration, commands, diagnostics and archives](experiments/teacher-match642.md)

In a subsequent controlled match on the same 32 opening pairs, the handcrafted evaluator beat the distilled student 57–1–6 at 250 ms per move using identical alpha-beta settings. The student's 10.2% score had a paired 95% interval of 0.0–34.2%, with all games replayed and zero time forfeits. [Evaluator control](experiments/teacher-match642.md#handcrafted-evaluator-control)

The same frozen student and binary passed the engine and loopback client conformance suites from the tournament server repository. [Bridge commands and test transcripts](experiments/chu-bridge.md)

## Material baseline with a bounded NNUE correction

On 36 development roots, the iteration 642 student chose the teacher's move 10 times and handcrafted search chose it four times. A 64-simulation teacher gave the choices nearly identical mean values. A candidate that combines the handcrafted material and advancement terms with a bounded contribution from the distilled student won all 24 depth-2 games against the original student. Against the handcrafted player it scored 60.4% at depth 2 and 56.3% at 24 ms/move. Neither paired interval against handcrafted excludes 50%. All 80 games passed referee replay. [Experiment, candidate, commands and archives](experiments/material-prior642.md)

At 250 ms per move, the same frozen candidate beat handcrafted alpha-beta with 253 wins, 17 draws and 210 losses over 240 fresh color-reversed openings. Its 54.5% score narrowly cleared 50% under the prespecified paired bootstrap interval (50.2%–58.8%). The conservative paired Hoeffding interval included 50% (45.7%–63.2%). The candidate outscored its opponent on 73 openings, split the points on 118 and was outscored on 49. All 480 games passed referee replay, with zero time forfeits. This supports a modest advantage for the learned correction at this clock. [Match report](results/material-prior642-250/REPORT.md) · [Protocol](experiments/material-prior250.md)

In the subsequent direct CPU match, full AlphaZero iteration 642 outscored the material-prior candidate at both clocks. The candidate scored 30 wins, 32 draws and 66 losses at 250 ms (35.9%, paired 95% interval 19.0%–52.9%) and 10 wins, 12 draws and 42 losses at one second (25.0%, 1.0%–49.0%). The prespecified interval supports an AlphaZero advantage at one second and leaves the 250 ms ordering unresolved. The candidate never forfeited. AlphaZero forfeited once at 250 ms. All 192 games passed referee replay. [Results, protocol and game archives](experiments/material-prior642-vs-az642.md#results)

On 36 development positions the frozen material-prior player with principal variation search reached depth four with the same moves and scores, 30.8% fewer nodes and 29.9% less time than full-window search. About 96% of the candidate's nodes in the scored match were quiescence nodes. A separate depth-three profile attributed about 60% of sampled self time to legal move generation and its single-move emission helper. The next strength comparison is PVS on versus off with the same evaluator and fresh paired openings. [Search profile, raw rows and reproduction commands](experiments/search-profile642.md)

The 250 ms PVS match launched with 160 fresh color-reversed pairs on the frozen build. Independently, an opt-in change to quiescence leaf move generation cut depth-four wall time by 15.1% on those 36 development roots. All moves, scores, node counts and TT cutoffs agreed with the original binary at depths three and four. The leaf change is available for a separate equal-clock test. [PVS match design and status command](experiments/pvs642-250.md) · [Leaf implementation, tests and measurements](experiments/fast-qleaf642.md)

PVS finished the 250 ms match with 164 wins, 18 draws and 138 losses, scoring 54.06% over 160 opening pairs. Its primary paired bootstrap 95% interval was 49.06%–58.91%, leaving the strength advantage unresolved. PVS on reached median depth 4 versus 3 for PVS off at identical median decision times. Neither side forfeited and all 320 games passed referee replay. [Match results and search measurements](experiments/pvs642-250.md#results)

The scored FastQLeaf test launched at 250 ms per move on 512 fresh color-reversed openings. Both players use the frozen material-prior NNUE and the same development binary with PVS off. The primary estimate is the FastQLeaf-on score after all 1,024 games, with uncertainty from resampling whole opening pairs. [Design and progress command](experiments/fast-qleaf642.md#scored-equal-clock-strength-test)

FastQLeaf on finished with 506 wins, 56 draws and 462 losses, scoring 52.15%. The prespecified paired bootstrap 95% interval of 49.61%–54.69% includes an even match. Median nodes per decision rose 5.5% with the option enabled, and both settings reached median depth three. All 1,024 games passed referee replay, with zero time forfeits. [Match report and verified game archive](experiments/fast-qleaf642.md#match-results)

For a proposed NNUE residual-training experiment, iteration 642 regraded 24 pairs of alternative moves from 12 development games. Its 64- and 256-simulation preferences agreed on 21, reversed on two and tied on one. Even at 256 simulations, 14 pairs were within one percentage point of expected score. This motivates a phase-balanced label pilot and a value-only control before training at scale. [Label audit and proposed training comparison](experiments/sibling-labels642.md)

The 256-position labeling pilot finished in 14m50s on four CPU cores. Across 127 source games, 292 ordinary move pairs had a 64-simulation gap of at least one percentage point. Of these, 274 kept their ordering at 256 simulations (93.8%, whole-game bootstrap interval 90.3–96.8%). The incumbent static NNUE missed or tied 150 of those stable preferences. Its frozen material and correction cap leave 82 within reach in principle. This supports a 2,048-root training experiment with a value-only control and separate held-out games. [Completed pilot and training decision](experiments/sibling-pilot642.md)

The 2,048-root follow-up uses 1,638 training and 410 validation positions from separate game pools. Compare value-only and value-plus-ranking fits with the 16-unit architecture and correction cap fixed, then play the selected export against the incumbent on 240 fresh paired openings at 250 ms. Source generation completed with 1,024 games and 298,890 legal plies in 331.12 seconds. [Protocol, commands and status](experiments/sibling-train642.md)

The completed 2,048-root experiment selected the value-plus-ranking export on 410 held-out positions. It agreed with the teacher on 47.0% of the 463 scored move pairs, compared with 43.3% for the incumbent and 42.5% for value-only (half credit for ties). Against the incumbent it won 259, drew 30 and lost 191 at 250 ms per move, scoring 57.1% over 240 fresh color-reversed openings (paired 95% bootstrap interval 53.2–60.9%). Both players used the same single-threaded search and all 480 games passed referee replay. A direct match with value-only would isolate the contribution of the ranking loss. A separate match against frozen AlphaZero 642 is needed to measure the remaining strength gap. [Match report](results/sibling-train642/match/REPORT.md)

At one second per move on a single Ryzen 9 9955HX CPU core per game, the selected value-plus-ranking NNUE won 33, drew 45 and lost 114 against frozen AlphaZero 642. The NNUE scored 28.9% over 96 color-reversed opening pairs, with a prespecified paired 95% Hoeffding interval of 15.0%–42.8%. AlphaZero was stronger at this control. All 192 games passed referee replay and neither side forfeited on time. The previous NNUE scored 25.0% on a different opening suite, so the size of any improvement against AlphaZero remains uncertain. [Match report](results/sibling-train642-vs-az642/REPORT.md) · [Protocol](experiments/sibling-vs-az642.md)

On the earlier 256-root development pilot we compared the two frozen trained exports with the same alpha-beta search. The 292 eligible sibling pairs came from 133 roots in 100 games. Both children had ordinary searches at both teacher budgets, with at least one percentage point between their 64-simulation scores. We compared each model's ordering with the 256-simulation label, including reversals and giving model ties half credit. With static child scores the value-only and value-plus-ranking networks agreed with the teacher on 46.2% and 45.4%. Searching two plies from each child with its full game history and QDepth 2 raised agreement to 66.1% and 67.1%. The searched difference favoring ranking was 1.0 percentage point (95% whole-game bootstrap interval −1.3 to +3.3). Only the sampled siblings were compared. The pilot was excluded from fitting. A direct 250 ms playing match between these two exports would isolate the ranking objective at the clock where the new evaluator beat the incumbent. Reproduce from the checkout with `OPENBLAS_NUM_THREADS=1 /tmp/chu-research-env/bin/python research/diagnostics/sibling_search642.py`. [Counts, hashes and paired intervals](results/sibling-pilot642/searched-fits.json)

At 250 ms per move with identical alpha-beta search, the value-plus-ranking NNUE won 390 games, drew 43 and lost 367 against the value-only NNUE. It scored 51.44% over 400 fresh color-reversed opening pairs, with a prespecified paired bootstrap 95% interval of 48.19%–54.69%. It took more points on 109 pairs, split 193 and took fewer on 98. The strength advantage from adding the ranking loss remains unresolved for these two exports at this clock. All 800 games passed referee replay with zero time forfeits. An independent tally of the archive reproduced the opening assignments, score and interval. [Match report](results/ranking-ablation642-250/REPORT.md) · [Protocol](experiments/ranking-ablation642.md)

To measure the search cost of width before fitting a challenger, the value-plus-ranking 16-unit export was copied exactly into the first 16 columns of a signed 64-unit export, with zero weights elsewhere. Both visited the same 2,498,193 nodes and returned identical moves and scores over the 36 move-ranking development roots, at fixed depth 3, QDepth 2, PVS off, with empty pre-root history. Across four runs per width in balanced order on Ryzen 9 9955HX CPU 4, median suite times were 3.043 s and 3.242 s, respectively (6.1% lower throughput at width 64). This measures inference overhead in this search workload. Both exports implement the same evaluation. Reproduce with `nice -n 10 taskset -c 4 env OPENBLAS_NUM_THREADS=1 /tmp/chu-research-env/bin/python research/diagnostics/width_cost642.py`. [Saved roots, binary hashes and timings](results/sibling-pilot642/width-cost.json)

For a royal-dependent architecture, the existing searched sibling corpus has only 65 of 4,322 eligible training children with two royals for either side (30 roots, 23 source games), and five of 1,069 validation children (two roots, one game). Count kings and promoted elephants of each color on every child passing the existing ordinary-search filter at both budgets. Any comparison of separate heads for this regime needs broader game coverage. The Stockfish source consulted for conditional output stacks and accumulator refresh caching was revision `3e8fde75412e7c47fc140cd82022a395bc681d92`. [Layer selection](https://github.com/official-stockfish/Stockfish/blob/3e8fde75412e7c47fc140cd82022a395bc681d92/src/nnue/network.cpp#L140-L174) · [Accumulator cache](https://github.com/official-stockfish/Stockfish/blob/3e8fde75412e7c47fc140cd82022a395bc681d92/src/nnue/nnue_accumulator.h)

## Searched-label NNUE width and residual cap

Over three training seeds per cell, doubling the correction limit to ±284.375 cp at width 16 gave the best mean teacher ordering (47.19%) and value error (6.208 expected-score percentage points) on the game-disjoint validation split. The same cap at width 64 gave 45.39% and 6.427 points. Every paired interval for the width or cap ordering effect included zero. All twelve exports passed integer and incremental checks. The 16-unit doubled-cap median seed qualified for an 800-game, 250 ms match against the frozen value-plus-ranking incumbent. [Design, four-cell results and reproduction](experiments/width-cap642.md) · [Match manifest](results/width-cap642/match/config.json)

At 250 ms per move the 16-unit doubled-cap challenger won 393, drew 37 and lost 370 against the 16-unit original-cap incumbent. Its 51.44% score over 400 fresh color-reversed openings had a paired 95% bootstrap interval of 48.19%–54.69%. The challenger outscored the incumbent on 104 openings, split 201 and trailed on 95. All 800 games passed a second referee replay, with zero time forfeits. An independent tally reproduced the score and interval from the archived games. The strength ordering remains unresolved under this clock. The two exports also differ in how their positional output weights were trained. [Match report](results/width-cap642/match/REPORT.md) · [Game archive](results/width-cap642/match/games.json.gz)

## Screening NNUE input designs

Five arrangements of friendly and opposing piece-square weights at widths 16 and 64 produced ten designs. Three seeds and three source-game folds gave 90 verified integer exports. Across 1,985 out-of-fold sibling pairs, width 64 with separate friendly and opposing lion weights had the highest teacher-ordering agreement (49.99%, versus 49.34% for signed-16). Its 0.65-point advantage had a simultaneous game-bootstrap band of −1.21 to +2.52 percentage points. All nine comparisons to signed-16 included zero. Width 16 had lower expected-points error in all five designs. The pilot supports retaining the existing baseline while collecting broader labels for new feature families. [Experiment, results and reproduction](experiments/architecture-screen642.md)

At width 16, adding each lion's distance to the nearest enemy king or crown prince raised out-of-fold agreement with AlphaZero from 49.34% to 50.13% on 1,985 sibling pairs (gain 0.80 percentage points, paired 95% interval +0.13 to +1.48). Disabling only the learned distance rows returned agreement to 49.33%. The extra bookkeeping cost 1.11% of search throughput on identical trees. In the 250 ms playing pilot the distance model won 39, drew 9 and lost 48, scoring 45.31% (paired 95% interval 34.90%–55.73%). All 96 games passed referee replay with zero forfeits. The signed control remains the playing baseline. [Design, diagnostics, match and commands](experiments/lion-royal642.md)

The defended-royal follow-up labeled 224 decisions from distinct fresh games or guided legal openings. Replaying 1,024 ordinary games found 1,011 qualifying lion approaches in 475 games, all against a single royal. The two-royal supplement used legal continuations favoring elephant promotion. On the natural holdout, after adding 128 training roots, signed-16 scored 73.15% and signed-16 with distance scored 76.54% on 54 ordinary sibling pairs (difference +3.40 points, paired 95% interval 0.00 to +8.16). All four configurations scored 85.19% after two child plies. Only three ordinary pairs came from defensive decisions. Search avoided every verified immediate loss in the 18 natural decisions with an ordinary alternative. Retain the playing baseline and collect positions with at least two defensible alternatives. [Protocol, results, costs and reproduction](experiments/lion-encounters642.md)

A follow-up sampled two distinct, immediately viable defenses per position from 256 fresh games or guided openings. On 14 qualifying natural held-out games out of 96, two-child-ply agreement with the 1,024-simulation teacher rose from 64.29% for the previous signed NNUE to 67.86% with extra 256-simulation labels and 69.05% with the same positions labeled at 1,024. The primary gain of 4.76 percentage points had a paired interval of 0.00 to +11.90. All 14 teacher preferences were stable across the two budgets. On 12 independently proven three-ply contrasts every model found the longer-surviving defense after search. In one verified game both king moves avoided immediate loss, but one lost within three plies and the other within five. Retain the playing baseline and screen for informative ordinary preferences before scaling label generation. [Protocol, complete results, tactical certificates and commands](experiments/surviving-defenses642.md)

A screen at 256 AlphaZero simulations accepted 100 of 686 fresh lion-defense training pairs. On an independent holdout of 188 games with two viable defenses, the screen found 20 of 24 ordinary preferences separated by at least one percentage point at 1,024 simulations, with one extra flagged pair. Adding the 100 shallow-labeled pairs improved the signed NNUE's two-ply choices by 0.1040 percentage points of teacher expected score versus its prior model. Relabeling those same pairs at 1,024 changed the score by −0.0121 points compared with shallow labels (paired 95% interval −0.0343 to +0.0016). The shallow-label student advanced to a match against its prior on fresh paired openings. [Frozen design, results, costs and commands](experiments/screened-defenses642.md)

At 250 ms/move, the 256-label signed-16 model scored 87 wins, 8 draws and 97 losses against the previous signed-16 model from the same training seed. Its score was 47.40% over 96 fresh color-reversed opening pairs (paired 95% interval 40.89%–53.65%). All 192 games passed independent referee replay, with zero time forfeits. Both models reached median depth 3 and searched about 760,000 nodes/second. The previous signed model retains its baseline role. [Match design, results and reproduction](experiments/screened-defenses642.md#paired-playing-strength-match-at-250-ms)

The new opt-in three-ply root safeguard proved 28 of 33 known losses with 2,000 nodes per proposed move and rejected none of 219 certified alternatives surviving the horizon. With the previous signed-16 export on both sides at 250 ms/move, guard on scored 21 wins, 2 draws and 25 losses over 24 fresh color-reversed openings (45.83%, paired 95% interval 37.50%–54.17%). Direct proof work consumed 0.31% of its move time. An independent full-width verifier confirmed the first rejected move in each of 30 affected games. At the guarded engine's completed depth, ordinary search achieved the same three-ply outcome on all 30 positions. Keep the guard available for controlled tests. [Upstream study, implementation, proof audit, match and commands](experiments/root-guard642.md)

Frozen AlphaZero 642 beat the signed-16 NNUE with that safeguard enabled on one Ryzen 9 9955HX core per game. In the primary one-second match AlphaZero won 32, drew 11 and lost 5, scoring 78.1% (opening-paired 95% interval 69.8%–86.5%). At 250 ms AlphaZero won 42, drew 17 and lost 13, scoring 70.1% (63.2%–77.1%). All 120 games passed referee replay. AlphaZero incurred the sole time forfeit at 250 ms. At one second NNUE reached median depth four and its guard rejected proposed moves on 144 of 13,400 decisions. [Protocol, both matches, diagnostics and game archives](experiments/guard-vs-az642.md#results)

The disagreement pilot generated 36 fresh guarded NNUE–AlphaZero 642 games and played both proposed moves from 72 disagreements to termination with two player assignments per move, yielding 288 continuations. Adding 48 training decisions to the signed-16 fit changed its two-child-ply choice on the held-out task from 56.25% to 55.21% mean continuation points. In 48 games at 250 ms per move the challenger won 20, drew 2 and lost 26 against the incumbent (43.75%, paired 95% interval 31.25%–56.25%). All games passed referee replay and neither player forfeited. Both assignments strictly favored the same move on only 10 of 72 disagreements. Retain the incumbent. [Results and game archives](results/disagreement-rollouts642/REPORT.md) · [Protocol](experiments/disagreement-rollouts642.md) · [Reproduction](results/disagreement-rollouts642/README.md)

Quadrupling continuation work to 240,000 alpha-beta nodes and 32 MCTS simulations per move yielded a strict preference under both player assignments on 5 of the 48 training disagreements, versus 6 at the original budget. None of the six earlier directions survived. One reversed, one split by assignment, two tied in one assignment and two tied in both. Four previously unresolved positions acquired strict preferences. All 192 stronger games passed replay. The prespecified training-data rule selected deeper AlphaZero 642 search scores. The export has 94 ordinary value targets and 17 sibling rankings stable with at least a one-point expected-score gap at both 256 and 1,024 simulations. Of the six largest ordinary deep-search gaps, both stronger assignments supported one, opposed one, and gave mixed or tied evidence on four. The playing incumbent remains signed-16. [Report, individual transitions and data](results/strong-continuations642/REPORT.md) · [Frozen protocol](experiments/strong-continuations642.md)

We compared deep AlphaZero 642 scores with the original two-continuation rollout labels on the same 48 additional training disagreements, keeping the signed-16 model and three fit seeds fixed. On 141 disagreements frozen before fitting from 72 fresh games, the search-labeled students gave up 1.264% of teacher expected score at two additional child plies, compared with 1.304% for matched rollout labels (gain 0.040 percentage points, game-paired 95% interval −0.014 to +0.114). The prespecified search-label candidate then won 97, drew 10 and lost 85 against the guarded incumbent at 250 ms per move. Its score was 53.125% over 96 independent color-reversed opening pairs (paired 95% interval 46.61%–59.64%). All games passed referee replay with zero time forfeits. The strength difference remains unresolved. [Protocol](experiments/supervision-transfer642.md) · [Results, exports and reproduction commands](results/supervision-transfer642/REPORT.md)

The two frozen signed-16 exports use 5,800 signed features and 16 accumulator channels with a single clipped linear readout. A referee-verified mirrored pawn advance gives both models exactly the same input as the starting board. Among the challenger's 4,681 ordinary training children, 4,170 fall in the home/home royal-rank group, while a split at 48 occupied squares gives 2,038 and 2,643 examples. This favors testing a shared accumulator with two material-phase heads before a nine-way royal-rank router. We registered an independent 970-pair, 250 ms rematch of the two unchanged exports. [Architecture audit](results/supervision-rematch642/ARCHITECTURE.md) · [Frozen protocol](experiments/supervision-rematch642.md) · [Confirmation report](results/supervision-rematch642/REPORT.md)

The independent confirmation favored the deep-label signed-16 export at 250 ms per move on the Ryzen 9 9955HX. It won 981, drew 95 and lost 864, scoring 53.02% across 970 fresh color-reversed opening pairs (paired 95% bootstrap interval 51.06%–55.00%). All 1,940 games passed referee replay with zero time forfeits. Independent re-generation of the openings and re-tallying of the archive reproduced the score and interval. This meets the promotion criterion for use as the 250 ms NNUE reference. Both searchers completed median depth three and spent 47.75 summed decision-hours in total. The pilot's 96 pairs were excluded. [Confirmation report](results/supervision-rematch642/REPORT.md) · [Verified audit](results/supervision-rematch642/audit.json) · [Confirmed NNUE weights](results/supervision-transfer642/models/search-1234200.nnue)

AlphaZero 642 beat the promoted signed-16 at both clocks. NNUE scored 21.88% at one second (7 wins, 7 draws, 34 losses in 24 pairs) and 34.72% at 250 ms (18 wins, 14 draws, 40 losses in 36 pairs). All 120 games passed referee replay with zero time forfeits. [Completed rematch and paired intervals](results/promoted-vs-az642/REPORT.md) [Protocol and status command](experiments/promoted-vs-az642.md) · [Frozen players, openings and clocks](results/promoted-vs-az642/config.json)

A fixed-work CPU probe widened the promoted evaluation with zero-valued channels. All five widths chose the same moves and searched 59,140 nodes. Relative throughput was 95.4% at 64, 80.9% at 256, 50.1% at 1,024 and 33.3% at 2,048. This measures the cost a learned wider evaluator would need to recover through better decisions. [Benchmark, interpretation and reproduction](experiments/wide-cost642.md)

The fine signed readout increased output precision 16-fold at the same ±284.375 cp cap. Its three width-16 controls reproduced the frozen legacy weights and reduced head-rounding error from 0.310 to 0.056 cp. Teacher accuracy and sibling ordering were effectively tied. An isolated native width-1,024 build exercised all 1,023 residual channels on an exactly equivalent network and passed 38,381 make/undo comparisons. [Results, formats and commands](results/readout-precision642/REPORT.md)

All nine independent-channel fits (widths 16, 256 and 1,024, three seeds) completed on the same 1,814-root corpus with the scale-2,048 readout and ±284.375 cp cap. Width 16 led on teacher move ordering (48.56%, 45.79%, 46.22%) and teacher value MAE (6.291, 6.575, 6.579 percentage points). The wider fits had measurably higher value error. The paired intervals for move ordering and the two-ply searched decision comparison included zero. Each wide fit trained every added feature column but retained only 44–59 nonzero residual readout coefficients. [Study, uncertainty, trained exports and reproduction](results/independent-width642/REPORT.md) · [Raw measurements](results/independent-width642/summary.json)

The 1,024-channel duration study reproduced all three original epoch-16 exports and optimizer states, then continued to epoch 32. Training loss improved from 0.55847 to 0.55016 by epoch 24. Held-out loss was 0.59325 at epoch 16 and 0.59300 at 32 (paired 95% change interval −0.00256 to +0.00200). The lowest observed three-seed mean validation loss was 0.59170 at epoch 8. At epoch 32 the wide export still had higher teacher-value MAE than the duration-matched narrow control, by 0.217 percentage points. [Curves, source verification and reproduction](results/duration642/REPORT.md)

### Doubling the independent NNUE training games

Expanded the iteration-642 corpus from 967 to 1,934 source games and ran matched widths 16 and 1,024 through 32 epochs. On the same 204 validation games the wide model’s exported value error rose from 6.707 to 6.769 percentage points between epochs 8 and 32. Doubling the games changed that late-training effect by −0.015 percentage points (paired 95% interval −0.079 to +0.051). At epoch 32 the expanded wide model had lower combined loss but 0.184 points higher value error than width 16. The added data were broad positions, reducing the fraction of specialized tactical examples. [Curves, uncertainty, costs and reproduction](results/double-games642/REPORT.md)

### Ranking loss at width 1,024 on the expanded corpus

Six matched fits isolated the effect of the 0.1 ranking weight. On the same 204 development games, removing it reduced epoch-32 teacher-value MAE from 6.769 to 6.117 percentage points (paired 95% improvement 0.477 to 0.833). The joint arm had 3.64 percentage points higher sibling ordering agreement (−0.04 to +7.33). All 24 ranking-enabled exports reproduced the previous study byte for byte. A paired equal-clock match would test how these offline differences affect play. [Report, learning curves and reproduction](results/wide-objective642/REPORT.md)

### Paired 250 ms match of the two wide training objectives

On 240 fresh, color-reversed ten-ply openings, the epoch-32 value-plus-ranking exports won 256 games, drew 18 and lost 206. Their score was 55.21% (95% interval 50.73%–59.58%, resampling opening pairs within each training seed). Joint scores across the three fixed seed pairs were 60.00%, 52.81% and 52.81%. All 486 games, including six supplementary games from the initial position, passed referee replay without a clock forfeit. Both arms used the same single-threaded guarded 1,024-channel engine and iteration-642 training corpus. Value-only training had produced lower offline value error. [Match report and game archive](results/wide-objective-match642/REPORT.md)

Iteration 842 is now the designated teacher for new NNUE experiments. The downloaded and frozen copies match SHA-256 `f362a57b7202ef11aa4410485ec06ee43ac16bc3c8b9766f93eb128472b72994`; step 168600 passed strict loading and a 64-simulation lishogi search on CPU. Iteration 742 remains the frozen teacher for the completed scale pilot. [Teacher registry](models/current-teacher.json) · [Verification](results/teacher-842/config.json)

### Paired 250 ms match of width 16 against width 1,024

On 240 fresh openings played twice with reversed colors, the epoch-32, value-plus-ranking 16-channel NNUE won 333 games, drew 19 and lost 128. Its 71.35% score had a seed-stratified, opening-paired 95% interval of 67.71%–74.90%. It led for each of the three matched training seeds. On the Ryzen 9 9955HX it searched a median of 173,983 nodes per decision against 65,425 for width 1,024, reaching at least four plies on 37.0% versus 15.4% of decisions. All 480 games passed independent referee replay without time forfeits. This supports using width 16 as the equal-clock baseline for the next teacher-742 trial. [Full report, seeds and search diagnostics](results/joint-width-match642/REPORT.md) · [Replayable game archive](results/joint-width-match642/games.json.gz)

### Width 16 against width 1,024 at longer move budgets

The 16-channel NNUE won at all five clocks. On the same 72 color-reversed openings, width 1,024 scored 30.9% at 250 ms, 30.9% at 1,000 ms, 27.4% at 2,000 ms, 24.0% at 4,000 ms and 23.6% at 8,000 ms. Each width used the same three frozen teacher-642 value-plus-ranking exports throughout. The primary paired change from 250 to 1,000 ms was 0.0 percentage points (95% interval −10.1 to +10.1). At eight seconds the exploratory change was −7.3 points (−18.1 to +3.5). The data show a clear width-16 lead at each clock. The observed decline in the wider model’s score is less certain. [Scores, intervals and diagnostics](results/joint-width-clock642/REPORT.md) · [Prespecified design and reproduction](experiments/joint-width-clock642.md)

At eight seconds, width 16 searched a median of 4.62 million nodes per decision and completed a median depth of five plies. Width 1,024 searched 1.89 million nodes and completed four plies. All 576 new games passed referee replay with zero time forfeits. The short-clock control was drawn from the earlier verified match on the same host. These games measure the width/time tradeoff in this search implementation under lishogi rules on the Ryzen 9 9955HX. [Eight-second scores by training seed and matched opening diagnostics](results/joint-width-clock642/8000/summary.json)

### Width-16 time odds and compensated width-1,024 matches

The width-16 self-matches hold the control at 250 ms and give the identical challenger 250, 1,000, 2,000, 4,000 and 8,000 ms. The cross-width comparisons give both players 170,000 nodes or give the 1,024-channel player 700 ms against width 16 at 250 ms. Each uses the previous clock series’ 72 paired openings, three matched training seeds and frozen teacher-642 epoch-32 exports. The comparison with exact node budgets records early stops and elapsed time. [Verified results and search diagnostics](results/search-budget642/REPORT.md) · [Design, controls and reproduction](experiments/search-budget642.md)

With 170,000 nodes per move, the two widths tied at 68 wins each and 8 draws. Width 1,024 scored 50.0% (paired 95% interval 43.4% to 56.6%), a gain of 19.1 percentage points over its earlier equal-time score on the same openings (paired interval +10.1 to +28.1). The median decision took 687.2 ms for width 1,024 and 259.6 ms for width 16. In the complementary 700/250 ms match, width 1,024 scored 46.9% (39.2% to 54.5%) and median search counts were within 2% of one another. Both comparisons support a substantial throughput contribution to the previous equal-time gap. These matches cover one equal-node budget and three frozen seed pairs.

Against its identical 250 ms copy, the width-16 challenger scored 58.33%, 81.25%, 90.63%, 96.88% and 97.92% as its budget increased from 250 to 8,000 ms. In the 250/250 control, all 67 pairs that chose different moves first diverged at different completed search depths. The direction of the 58.33% control imbalance remains unexplained. The primary gain at 1,000 ms was 22.9 points over that observed control (paired interval +13.9 to +31.6). All 1,008 new games passed referee replay with zero time forfeits. The seven conditions used 16.0 elapsed playing hours including scheduling delays and 110.7 aggregate hours in completed search decisions. [Complete result table and diagnostics](results/search-budget642/REPORT.md)

### Why the matched 1,024-channel evaluators used little of their width

The three epoch-32 wide exports had only 5, 4 and 4 nonzero residual output coefficients, already sparse before quantization. The narrow controls had 10, 8 and 10. A lossless 16-slot representation of each wide export reproduced every native validation score and all recorded decisions and work counters on 24 paired fixed-node searches, using 41% of the original elapsed time in aggregate. At the same correction cap, proportional rescaling kept all 1,023 outputs and improved training loss from 0.56711 to 0.55476. Validation MAE moved from 6.769 to 6.802 pp, with no clear gain. On the 1,069 ordinary validation children, 4–5 principal components explained 90% of the dense channels’ contribution variance. Doubling the cap under the original training rule improved held-out combined loss to 0.58634 but gave no clear improvement in teacher-value MAE or sibling ordering. No playing-strength comparison was performed on the new fits. [Investigation, paired estimates and reproduction](results/channel-use642/REPORT.md)

### Eight-unit nonlinear readout at width 1,024

Three matched teacher-642 fits tested a single clipped mixing layer against the proportionally rescaled linear control. At 170,000 nodes per move the nonlinear player scored 45.83% (65 wins, 2 draws, 77 losses across 72 color-reversed openings; paired 95% interval 38.89%–52.78%). All 144 games passed independent referee replay. Agreement with the teacher on 463 held-out sibling pairs was 44.67% versus 44.78%. The estimated difference was −0.11 percentage points (−3.89 to +3.55). At epoch 32, over 99% of the candidate's eight float activations were at a clipping endpoint across the ordinary held-out children. All 1,023 residual input channels could still affect the integer evaluation somewhere on the panel. The trial gives no basis to promote the new readout over the dense linear control. [Results, architecture comparison and reproduction](results/nonlinear-head642/REPORT.md)

### Lower learning rate for the eight-unit mixer

Three seed-matched fits reduced Adam's rate from 0.002 to 0.0002 only for the mixer weights and biases. At epoch 32, the fraction of held-out activations inside the clipping interval rose from 0.73% to 6.12%. The mean training loss fell from 0.5844 to 0.5413 while held-out loss rose from 0.6002 to 0.6111. Teacher ordering fell from 44.67% to 43.48% (paired difference −1.19 percentage points, 95% interval −3.21 to +0.86). The result fell below the preregistered +1 pp threshold for a strength match. A control replay produced the original export byte for byte, and all three candidates passed native checks. [Experiment results and reproduction](results/nonlinear-rate642/REPORT.md)

### Early stopping with independent teacher-642 confirmation

Three reduced-rate replays reproduced the previous epoch-32 exports. The prespecified move-order criterion chose epoch 1 on 204 development games (45.36% agreement versus 43.48% at epoch 32). Across 192 fresh games, 384 roots and 461 eligible move pairs, the two checkpoints agreed with AZ-642 on 49.57% and 49.49%. The paired difference was +0.07 pp (95% interval −2.55 to +2.68). Epoch 1 reduced absolute value error by 0.202 pp (−0.373 to −0.034). Its secondary ordering comparison with original-rate epoch 32 was +2.89 pp (+0.27 to +5.62), which changes two training settings. Playing strength remains unmeasured. [Full confirmation, learning curves and commands](results/nonlinear-early642/REPORT.md)

### AlphaZero-742 searched-label scaling run

Started a nested 10,000 versus 50,000 usable-child comparison at 3,648 optimizer updates, followed by a continuation to 14,592 updates on the larger corpus. A timed pilot labeled 48 roots in 95.12 seconds and yielded 130 ordinary child values. The first three seeded Adam updates used 32 shared training roots and were checked against native inference. Strength and model-selection results are pending. [Protocol and monitoring](results/scale742/README.md)
