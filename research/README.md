# Alpha-beta chu shogi

Run these commands from the root of the **chushogi** repository. The player and
referee need a C++17 compiler and pthreads. The research runner uses Linux CPU
affinity and Python 3.11 or newer. NumPy is sufficient for the NNUE trainer.
PyTorch is needed for the separate AlphaZero evaluation server.

```sh
make -j3 chushogi-gen chushogi-ab ab-lab
make ab-test
python3 -m venv /tmp/chu-research-env
/tmp/chu-research-env/bin/pip install numpy==2.5.5
/tmp/chu-research-env/bin/python tests/ab_export_test.py
```

The tested machine ran Python 3.14.4. Use a Python version supported by the
pinned NumPy wheel when reproducing the weights. The player understands the
USI-Chu handshake and the existing board/move notation. For interactive use,
start `./chushogi-ab`, enter the following lines, and wait for `bestmove` before
sending another position. Send `stop` to interrupt or `quit` to exit.

```text
usi
setoption name EvalFile value research/models/pilot.nnue
setoption name Threads value 1
setoption name QDepth value 2
isready
usinewgame
position startpos moves 8i8h
go id 1 movetime 200
```

Set `EvalFile` to `research/models/color16.nnue` to use the color-separated
network, or to `handcrafted` for the material and advancement evaluator. `go depth N` and `go nodes N`
support fixed-work diagnostics. `btime/wtime`, increments and byoyomi are in ms.
The search keeps the previous completed iteration on interruption and starts
with the first legal move as its fallback. At an already finished root the USI
response is `resign`. The match referee checks the result before asking for a
move. The analysis extension `eval` returns a side-to-move static score.

For paired CPU games against the frozen iteration 642 AlphaZero player, see the
[direct match](experiments/teacher-match642.md). For a game on the tournament
server, use the existing [USI-Chu to CSA bridge](experiments/chu-bridge.md).

## Current AlphaZero teacher

New NNUE labeling experiments use the checkpoint named in the [teacher registry](models/current-teacher.json). Run `python3 research/current_teacher.py` from the repository root to resolve a verified local checkpoint path. Iteration 842, training step 168600, is the designated current teacher; it passed strict loading and a 64-simulation CPU search under lishogi rules. [Verification receipt](results/teacher-842/config.json). Earlier 742 and 642 studies retain their frozen inputs.

## Rules and search

The experiment uses the repository's **lishogi** move generator and status
implementation, plus the history policy of `az/eval_match.py`. A fourfold
occurrence of board, turn and lion-capture square draws, including perpetual
check. The initial position counts once. Ply 1000 draws. Position outcomes take
precedence over these history draws. Full USI histories reconstruct the prior
keys. A bare SFEN starts a new observed history, with its fourth field setting
the ply count. JCSA differs in lion trading, promotion and baring.

* The generator emits single and double moves. The latter can capture on
  either step or both. Returning to the origin captures the intermediate piece
  (igui), or passes via an empty square (jitto). Different legal spellings
  remain distinct moves even when they lead to the same board.
* Nonadjacent protected lions generally survive a lion capture. A substantial
  intermediate capture permits the trade. X-rays and insignificant defenders
  matter. After a non-lion captures a lion, the next non-lion cannot take a
  lion elsewhere, including on a falcon/eagle intermediate step. The
  capture-square exception includes a kirin promoted on that square.
* The promotion zone is the furthest four ranks. Entry, a capture starting or
  ending in the zone, or a last-rank pawn/lance move can permit promotion.
  Declining is legal. Promoted roles remain distinct, including pieces with
  the same movement as an original. Pieces never drop or demote.
* A king and a promoted elephant (crown prince) are both royal. Exposing a
  royal is legal. Loss of the last royal loses. A side with no legal move
  loses. Two lone unattacked royals draw, excluding dead pawns/lances.
* For baring, the losing side has just one live royal piece. The winning side
  has a royal, no attacked royal, and at least two counting pieces, including
  royals. Pawns, go-betweens and dead pieces do not count for the winner.
  With exactly two counting pieces, adjacency to the lone royal prevents
  the baring win. The referee evaluates royal loss, baring, stalemate, then
  insufficient material in that order.

The handcrafted score is material plus a rank advancement bonus for live
nonroyals. The values are in `src/ab/state.cpp`. Both evaluators report 100
units per nominal pawn. Static scores saturate at ±24000. Terminal wins score
30000 minus distance in plies. The network has no authority over a terminal
outcome. At the root the engine tests legal children for all kinds of immediate
wins, including quiet baring and stalemate.

Full-width iterative negamax uses alpha-beta bounds, previous best move and
capture/promotion ordering. Capture ranking counts both lion victims. The
fixed-size TT stores 131072 entries per worker. Its key covers piece identity
and square, side, lion flag, rules, absolute ply, and a 64-bit fingerprint of
the multiset of reversible-history keys. Capture/promotion starts a fresh
history window because earlier boards can no longer recur. Undo restores the
old window, counts, hash, evaluation and accumulator. TT score reuse requires
equal remaining depth and compatible bounds. Forced-win distances convert
between root and node coordinates. Tables are cleared between searches.

Quiescence searches captures on either step and promotions. If any friendly
royal is threatened, or either side has at most two live pieces, it searches
every legal move with no stand-pat cutoff. Thus it can find quiet escapes,
countercaptures and baring moves. QDepth bounds the extra plies. At the hard
frontier it checks terminal state, repetition and immediate captures of the
last royal before static evaluation. Quiet threats beyond that horizon can
still be missed. The optional PVS uses a null **window** and full-window
re-search on a score between alpha and beta. A legal pass always changes turn
and enters history. Parallel search sets a bound with the previous principal
move, then searches remaining root moves on workers with private state and
tables. Equal-scoring moves can depend on worker scheduling.

The optional three-ply defensive safeguard checks whether the opponent can force a terminal win after a proposed move. Set `RootGuardNodes=2000` to try the pilot configuration or zero for the baseline. See the [implementation, upstream comparisons, tests and pilot](experiments/root-guard642.md).

## Verification and diagnostics

```sh
python3 tests/rule_test.py --binary ./chushogi-gen
python3 tests/jcsa_test.py --binary ./chushogi-gen
python3 tests/perft_test.py tests/perft_cases.tsv --binary ./chushogi-gen
python3 tests/casefile_test.py tests/chushogi_cases.tsv --binary ./chushogi-gen
# Compile the pre-change generator in a separate checkout to compare all moves.
git worktree add --detach /tmp/chu-original ea6f874e5cad3ba8ccaf08bd2268a0f4e5a5481d
make -C /tmp/chu-original chushogi-gen
python3 research/compare_moves.py /tmp/chu-original/chushogi-gen
python3 research/bench.py research/runs/bench --cpus 4-7
./ab-lab evalbench research/models/pilot.nnue < tests/perft_cases.tsv
./ab-lab solve 2 10000 '11k/1P10/12/12/12/12/12/12/12/12/12/11K b - 1'
```

The independent bounded solver considers every legal attacker and defender
move. Results are `win`, `no-within-depth` and `unknown` on node exhaustion.
It starts with the supplied SFEN's observed history. The repository also has
a separate checking-move tsume solver. Ordinary perft counts geometric legal
paths and ignores terminal adjudication. The new terminal-aware test instead
counts an ended subtree once, including at a fourth repetition or ply cap.
Both definitions give 36 and 1296 from the initial board at depths 1 and 2.

`ab-test` exercises per-move full refresh and copy/apply on every fixture edge,
nested undo on seeded legal trajectories, special captures, a checking move
answered by an undefended gold capture, a quiet winning promotion, simultaneous
capture of two royals, quiescent recaptures, the solver budgets and USI stop.
The shallow exhaustive oracle copies positions, uses referee status, and has
the same declared static horizon as QDepth 0. The fixed-work benchmark checks
that PVS and root parallelism preserve all baseline scores.

## NNUE training and inference

The trainer supports `--features signed` (the original pilot) and
`--features color` (independent friendly and enemy piece-square weights).
The color model maintains one accumulator for each player's perspective.
See the [file format, controlled comparison and reproduction commands](experiments/color16.md).

The signed pilot has 39 role-count features, 5616 role-square features, 144 last-lion
squares and one tempo feature. Each piece adds a signed role and role-square
row. Gote pieces subtract rows after a rank mirror. The last-lion square is
oriented to the current player and changes sign with the turn, as does tempo.
The transform maintains one Sente-oriented accumulator. The output reverses
sign for Gote. Colors, promotion provenance, and every individual royal
are represented. Repetition/ply are handled by search. Signed aggregation
can lose information about opposing mirrored pieces.

The original signed network has 5800 inputs, 16 clipped hidden units and a linear output,
92816 trainable weights and no biases. Unit zero starts at one quarter of
material in pawns, clipped to ±128, with output weight four. The other 15
units have signed saturation at ±1. All weights train. Hidden rows store
little-endian int16 at scale 256 and output weights int16 at scale 128.
Its 16 active int32 lanes add/remove rows for the unique changed
squares and old/new rule flags. At most 290 signed rows can be active even
on a completely occupied board. Summing arbitrary int16 inputs and the
intermediate updates fits int32. Products, summation and the conversion to
centipawns use int64. The 185640-byte export begins with `CHUNN001`. C++
checks the header and exact payload length.

The signed fine-readout format `CHUNN005` uses int16 output weights at scale 2,048. The regular build supports widths 16 and 64. An isolated build can select 256, 1,024 or 2,048 as its wide width with `CHU_NNUE_WIDE_WIDTH`. [Format, rounding control and native 1,024-channel check](results/readout-precision642/REPORT.md)

For the newer layered `CHUNN007` experiments, see the [wide NNUE design, results, and reproduction commands](experiments/wide-nnue.md). These use a 1,024- or 2,048-wide feature accumulator followed by a trainable two-layer clipped readout.

For an independent review of why larger NNUEs have not reliably beaten smaller ones, including matched-data results and the corrected 842 initialization experiment, see the [NNUE width review handoff](experiments/nnue-width-review.md).

The experimental signed lion-distance export uses `CHUNN004`, layout 3,
and adds 11 rows for the distance to each lion's nearest opposing royal.
The resulting 16-unit model has 92,992 stored weights. Each lion can add
one extra row, giving at most 434 active rows even on a full board. The
int32 accumulator accommodates this bound with arbitrary int16 weights.
Load it through the usual `EvalFile` option. [Training, export and playing comparison](experiments/lion-royal642.md)

One king-bucket scheme with 16 buckets would multiply the 5616 piece-square
rows by 16, raising the table alone to about 2.74 MiB. Royal moves crossing
buckets would require a refresh. A specification for multiple royals, loss
of a king while a prince survives, and elephant promotion would be needed
before trying this alternative.

The checkout includes 49 historical game trajectories as legal-move tests,
but has no AZ replay buffer or principal trained weights. Training here uses
new engine-generated games. Each seventh ply plays the shallow handcrafted
search choice. Other turns are uniform random legal moves. Each recorded row
has the full SFEN, raw static eval, and searched STM score (depth 1, QDepth 1).
The trainer uses the searched score, omits mate-band labels, and never treats a
terminal or truncated game as a numeric material target. This is handcrafted
search supervision. A separate experiment trains 16- and 64-unit signed
students from the frozen iteration 542 AlphaZero value head. Select the
wider model with `setoption name EvalFile value research/models/az542-signed64.nnue`.
The same trainer accepts `--width 16` or `--width 64`.
[Distillation commands and results](experiments/distill542.md)

```sh
taskset -c 2-9 python3 research/data.py research/runs/data480 --workers 8 --games 480 --seed 2100
OPENBLAS_NUM_THREADS=1 taskset -c 4 /tmp/chu-research-env/bin/python research/train.py \
  research/runs/data480 research/runs/net480 --epochs 12 --seed 37
sha256sum research/runs/net480/best.nnue research/models/pilot.nnue
```

Whole trajectory seeds are shuffled before the 80/20 split. Validation claims
duplicate encoded inputs first and training drops those duplicates. The
16-unit network uses minibatch Adam and Huber gradients. Selection minimizes
held-out MAE over completed epochs. Each atomic epoch checkpoint preserves the
optimizer, best weights and epoch counters. Deterministic epoch shuffles
allow a stopped run to resume with the same command. The command always
exports the selected network and evaluates its quantized weights. Data
generation resumes at trajectory boundaries. Run directories reject
incompatible manifests.

## Elapsed-time matches and SPSA

```sh
python3 research/match.py research/runs/final8 --a research/models/pilot.nnue \
  --b handcrafted --ms 8 --grace 10 --pairs 16 --seed 120000 --cpu 0
python3 research/match.py research/runs/final24 --a research/models/pilot.nnue \
  --b handcrafted --ms 24 --grace 10 --pairs 16 --seed 120000 --cpu 0
python3 research/spsa.py research/runs/tune --iterations 3 --seed 60000 --cpu 0
python3 research/match.py research/runs/tune-validation --all-openings --opt-a Advance=1 \
  --pairs 6 --seed 67000 --ms 12 --cpu 0
```

Both players, the referee and any CPU inference server inherit a single
logical CPU. Play one game at a time. The host supplies shared OS memory.
The harness records CPU, affinity, binary/model hashes, seed, rule settings,
opening histories, moves, elapsed decision times and available search
diagnostics. The fixed per-move clock starts after the position is accepted
and includes communication from `go` to `bestmove`. Each side receives the
same requested movetime and an identical explicit transport/scheduling
allowance. Exceeding the hard deadline loses. A player resignation loses,
and only the referee's terminal/repetition/length rules adjudicate. Illegal
moves and evaluation-server errors invalidate the run. Restart the same
command to continue from the last complete game. Use a separate output
directory and seed family for tuning, validation, and final matches.

The score is wins plus half the draws, divided by games. The 95% interval is
a fixed-sample Hoeffding bound on opening-pair means, treating different
pairs as independent draws from the prescribed opening design. The two
colors of one opening are a single observation. This conservative interval
can be wide. Inference applies to the tested opening design and time control.

SPSA perturbs the integer `Advance` bonus in centipawns per forward rank.
Its initial value is 2, range 0–12, and initial perturbation 2. The gain starts
at 4, perturbation and gain decay with exponents .101 and .602. The difference
estimate uses score above/below 50% and the actual clipped perturbation span.
One plus/minus match uses the same openings with sides reversed. Each
iteration saves its estimate, candidate and underlying games. Repeat the
same command or raise the iteration count to resume. A candidate needs a
separate held-out match before changing the default.

For a trained project AlphaZero checkpoint, use the repository's USI-Chu
binary and frozen CPU evaluation server. Install CPU PyTorch in the same
environment as NumPy. The trained iter_0542 comparison uses the [frozen match driver and allocation](experiments/iter0542.md). The following commands give the serial version of the same opening and clock design. Budget
roughly 2 × pairs × mean game length × movetime seconds for each control,
plus any clock allowance and setup time. Benchmark a separate calibration
opening before allocating the full run.

```sh
/tmp/chu-research-env/bin/pip install torch==2.12.1+cpu --index-url https://download.pytorch.org/whl/cpu
# Set AZ_CHECKPOINT to the specific project's trained .pt snapshot.
for ms in 250 1000; do
  /tmp/chu-research-env/bin/python research/match.py "research/runs/az-frozen-$ms" \
    --a research/models/pilot.nnue --b az --checkpoint "$AZ_CHECKPOINT" \
    --az-sims 1000000 --az-batch 1 --az-mate-nodes 5000 --az-probe-depth 3 \
    --az-probe-nodes 2000 --ms "$ms" --grace 40 --pairs 32 --seed 95000 --cpu 0
done
```

For a separately named handcrafted comparison, change `--a` and output
directory, keeping the same seeds and AZ settings. The harness warms the
frozen server first, checks its load banner and treats any AZ fallback error
as a failed experiment. Opening temperature sampling and the perpetual-check
guard are disabled for match play. The referee enforces fourfold repetition
for both sides. The existing USI MCTS still uses its internal early-recurrence
search heuristic. Across engines the independent resource is wall time.
Search nodes and MCTS visits serve only as diagnostics.

## Engineering references and licenses

The local chu rules and AZ code are based on revision
`ea6f874e5cad3ba8ccaf08bd2268a0f4e5a5481d`. The adjacent USI-Chu protocol
checkout was `ec1fff43b04f1e0f98dc209b00f9362699671e5b`. The chu repository
has no top-level license file in this revision. This change adds original
engine and trainer code and a locally trained model. It imports no upstream
source, chess/shogi network or external training records, and adds no
repository-wide license.

* Bound classification, mate-distance storage and sparse accumulator updates were studied in [Stockfish 3e8fde7](https://github.com/official-stockfish/Stockfish/tree/3e8fde75412e7c47fc140cd82022a395bc681d92/src). The license is [GPLv3](https://github.com/official-stockfish/Stockfish/blob/3e8fde75412e7c47fc140cd82022a395bc681d92/Copying.txt).
* Repetition handling, lookup scores and shogi search assumptions were reviewed in [YaneuraOu e9aa59a](https://github.com/yaneurao/YaneuraOu/blob/e9aa59a537c5aad7390cd05be80601cee89436ca/source/engine/yaneuraou-engine/yaneuraou-search.cpp). The license is [GPLv3](https://github.com/yaneurao/YaneuraOu/blob/e9aa59a537c5aad7390cd05be80601cee89436ca/LICENSE).
* The [Stockfish NNUE documentation](https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html) covers sparse refresh, clipping and quantization. The [documentation tree 3161956](https://github.com/official-stockfish/docs/tree/31619563dfbd42e6ec9b4899b4f4271aabc9d89c) pins the same trainer revision consulted here.
* The feature/export interface and quantization examples were reviewed in [nnue-pytorch aa7f481](https://github.com/official-stockfish/nnue-pytorch/tree/aa7f4818b42fdc0230f0f85e54046fb34085f348). Its license is [GPLv3](https://github.com/official-stockfish/nnue-pytorch/blob/aa7f4818b42fdc0230f0f85e54046fb34085f348/LICENSE).

The existing fixed-simulation evaluator also accepts the new player via
`python3 az/eval_match.py --port 51589 --ab ./chushogi-ab --ab-eval research/models/pilot.nnue --ab-ms 100 --games 2`.
This legacy diagnostic connects to an already running AZ evaluation server.
Use the paired elapsed-time harness above for the practical comparison.

