# Three-ply defensive safeguard for alpha-beta

The safeguard asks whether the opponent can force a win within **three more plies after our proposed move**. In a three-ply line the opponent attacks, we defend, and the opponent wins. A candidate also fails if it loses immediately. The verifier uses the same lishogi board endings, history and 1,000-ply cap as the playing search. A certificate requires a winning continuation against every legal defense. Capturing a single king can leave a crown prince in play.

## Engineering references

YaneuraOu's shogi alpha-beta player calls its fast mate-in-one detector at eligible non-root nodes on a transposition-table miss, when its king is out of check. It also calls the detector in eligible quiescence nodes. Its repository includes a limited three-ply mate routine. Its separate deep-learning MCTS engine can run a node-limited proof search on leaves. These are distinct code paths. We examined revision e9aa59a537c5aad7390cd05be80601cee89436ca. [Alpha-beta probe](https://github.com/yaneurao/YaneuraOu/blob/e9aa59a537c5aad7390cd05be80601cee89436ca/source/engine/yaneuraou-engine/yaneuraou-search.cpp#L2963-L2982) · [Quiescence probe](https://github.com/yaneurao/YaneuraOu/blob/e9aa59a537c5aad7390cd05be80601cee89436ca/source/engine/yaneuraou-engine/yaneuraou-search.cpp#L4953-L4984) · [Three-ply helper](https://github.com/yaneurao/YaneuraOu/blob/e9aa59a537c5aad7390cd05be80601cee89436ca/source/mate/mate.cpp#L22-L102) · [MCTS leaf probe](https://github.com/yaneurao/YaneuraOu/blob/e9aa59a537c5aad7390cd05be80601cee89436ca/source/engine/dlshogi-engine/UctSearch.cpp#L708-L738)

In Stockfish's standard chess player, the full search and quiescence recognize mate when the player in check runs out of legal evasions. The root search also handles incomplete loss scores explicitly when interrupted. We found no separate three-ply root-candidate veto in that playing path at revision 3e8fde75412e7c47fc140cd82022a395bc681d92. Both upstreams distribute GPLv3 license files. The chu implementation extends this repository's own legal-move solver and iterative deepening. No upstream code, data or networks were incorporated. [Stockfish terminal handling](https://github.com/official-stockfish/Stockfish/blob/3e8fde75412e7c47fc140cd82022a395bc681d92/src/search.cpp#L1577-L1593) · [Quiescence](https://github.com/official-stockfish/Stockfish/blob/3e8fde75412e7c47fc140cd82022a395bc681d92/src/search.cpp#L1874-L1884) · [Interrupted root search](https://github.com/official-stockfish/Stockfish/blob/3e8fde75412e7c47fc140cd82022a395bc681d92/src/search.cpp#L539-L562) · [Stockfish license](https://github.com/official-stockfish/Stockfish/blob/3e8fde75412e7c47fc140cd82022a395bc681d92/Copying.txt) · [YaneuraOu license](https://github.com/yaneurao/YaneuraOu/blob/e9aa59a537c5aad7390cd05be80601cee89436ca/LICENSE)

## Playing behavior

Set the USI option `RootGuardNodes` to a positive number of proof nodes per candidate. Zero selects the established playing baseline. The pilot uses 2,000. After a completed iteration, the engine checks its preferred move the first time it is proposed. The pre-existing immediate-win scan runs first. Checking attacks and royal captures get early consideration. Quiet attacks, legal passes, countercaptures, promotions and all other defenses remain in scope. The final-capture shortcut requires an actual legal move taking every remaining opposing royal. The history-aware verifier returns proven win, no win within three, or unknown on exhaustion. [Solver](../../src/ab/solve.cpp) · [Playing search](../../src/ab/search.cpp)

Only a proven loss removes a candidate. The search repeats the same depth with that move excluded and keeps the exclusion for the rest of the decision. An interrupted proof leaves the proposed move eligible. If the replacement search is interrupted, an earlier completed eligible choice takes priority over the remaining legal fallback. If every legal candidate is proved lost, the engine plays its originally preferred refuted move. This fallback makes no claim about longest survival. The defense probe operates independently of the evaluator and works with single-threaded search, threaded root search and PVS.

Proof nodes count against the engine's normal node limit and obey its stop flag and deadline. Across one decision the verifier gets at most four per-candidate node allowances and targets at most 10% of the move clock in direct proof work. Timers are polled between proof nodes. Re-searching for a replacement uses the ordinary search budget. `info` and match traces expose proof calls, nodes, unknowns, microseconds and the individual rejected moves. An unknown result or a move that was never probed can still lose. [USI implementation](../../src/ab/main.cpp) · [Match runner](../match.py)

## Verification

The tactical corpus contains 256 defending moves from 128 earlier held-out games, each replayed with its full history. A prior full-width solver had established 33 forced losses, 219 defenses surviving three plies, and four unknowns. At 2,000 nodes the guard proved 28 of the 33 losses, returned unknown on the other five, and issued zero false rejections on the 219 certified defenses. At one million nodes it reproduced all 252 established verdicts and found that the other four defenses also survived three plies. The regression suite covers mandatory AND branches, quiet baring wins, lion double captures, two royals, repetition, ply limits, threads, budget exhaustion, clock/stop behavior and the all-losing fallback. With the guard off, 36 depth-three NNUE searches exactly reproduced the earlier binary's moves, scores, nodes, quiescence nodes and TT hits (2,453,435 nodes). [Tactical verification](../results/root-guard642/tactics.json)

In a reproducible example from source game 1355823 at ply 193, the shallow pilot NNUE normally chose **8d7e**. With QDepth 0 and one main-search ply, a budget of one proof node returned unknown and kept that move. At 2,000 nodes the guard rejected **8d7e** and selected **8d8e**. An extended proof confirmed that the first move loses within three plies and the replacement survives that horizon. [End-to-end protocol regression](../../tests/ab_protocol_test.py)

## Playing pilot

The pilot uses the previous signed-16 export (training seed 1234200) for both players and the same binary, with 2,000 proof nodes per proposal on one side and zero on the other. We fixed 24 fresh ten-ply openings, seeds 1454200–1454223, with both colors on each opening, 250 ms per move and 40 ms referee grace. Each game uses one physical Ryzen 9 9955HX core, with twelve games in parallel, single-threaded CPU inference, QDepth 2 and PVS/FastQLeaf off. The primary score counts one for a win and half for a draw, with a 95% percentile interval from 50,000 resamples of the 24 opening pairs and no early stopping. [Frozen configuration](../results/root-guard642/config.json)

**Result.** Guard on won 21, drew 2 and lost 25, scoring **45.83%** across 24 opening pairs. The paired 95% interval was **37.50%–54.17%**. All 48 games passed referee replay. There were no time forfeits, and both players reached median depth three. The pilot leaves the playing-strength effect unresolved. The guard remains opt-in. [Playing results](../results/root-guard642/summary.json) · [Complete games and move traces](../results/root-guard642/games.json.gz)

Across 8,300 guarded decisions the verifier made 20,377 probes and returned unknown 14,042 times. It proved 2,266 candidate moves lost, concentrated in 104 decisions. Its own work took 6.36 seconds across 2,042.72 seconds of move-decision time (0.31%). Searching for replacements is charged to the main search and is outside that percentage. Multiple candidates can lose in one position, and a move proposed at shallow depth may already be refuted by ordinary deeper search.

**Did the guard save a move that ordinary search would miss?** We sampled the first rejection from each of the 30 games containing one. A separate pre-change full-width verifier reproduced all 30 losses. The move eventually played survived three plies in 19 cases and also lost within three in 11. We then gave the unguarded engine the same position, history, weights and completed depth as the guarded decision. It chose the identical move 28 times and obtained the same three-ply verdict in all 30 cases. This exploratory comparison holds depth fixed. It covers one event per affected game and cannot attribute game wins to the guard. [Per-position proof and control audit](../results/root-guard642/game-audit.json)

## Reproduce

From the chushogi checkout, build the playing engine, diagnostics and tests. The USI setting is `setoption name RootGuardNodes value 2000`. The live-trial command below performs local protocol conformance. A scored local match accepts `--opt-a RootGuardNodes=2000 --opt-b RootGuardNodes=0`.

```sh
make -j3 chushogi-ab ab-lab
make ab-test
python3 research/live_trial.py --check --root-guard-nodes 2000
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/tmp/chu-research-env/bin/python
nice -n 10 taskset -c 4-15 "$py" -u research/experiments/root_guard642.py
nice -n 10 taskset -c 3 "$py" research/diagnostics/check_root_guard642.py
nice -n 10 taskset -c 3 "$py" research/diagnostics/check_root_guard642.py --games
```

The pilot resumes by game. Its driver accepts `--status`. For one position, send a full USI `position` line on standard input to `./ab-lab guard3 2000`. This asks about the side to move, so include the proposed defense in the move history.
