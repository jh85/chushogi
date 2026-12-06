# Search costs with the material-prior NNUE

The scored match used full-window alpha-beta. Two measurements informed the next experiment. We counted quiescence nodes across the archived games, then ran an independent fixed-depth benchmark to compare full-window and principal variation search (PVS) and locate CPU costs.

## In the scored games

| Time per move | Recorded alpha-beta decisions | Total nodes | Quiescence nodes / total | Decisions reaching depth 5 or deeper |
|---|---:|---:|---:|---:|
| 250 ms | 38,749 | 8,155,147,463 | 95.69% | 14.6% |
| 1,000 ms | 18,645 | 15,155,373,373 | 95.97% | 34.4% |

Select each trace entry containing `qnodes` and divide the sum of `qnodes` by the sum of `nodes`. This includes the initial depth-zero leaf and all quiescence descendants. The median completed depth was four at both clocks. The longer clock increased the fraction reaching depth five. [Scored games, configuration and uncertainty](material-prior642-vs-az642.md)

## On 36 development positions

Use all three sampled roots from each of the 12 move-ranking development games (seeds 1064200–1064211) in seed and trajectory order. Each root starts from its saved SFEN, with its move number and lion flag and an empty prior repetition history. The rules are lishogi, fourfold repetition and a 1,000-ply cap. Both searches used the frozen material-prior export, one thread on Ryzen 9 9955HX logical CPU 14, QDepth 2 and advancement 2. Each root starts with a cleared transposition table. [Root positions and sampling](material-prior642.md) · [Network and identifier](../results/material-prior642/config.json)

| Depth | Full-window nodes | PVS nodes | Full-window seconds | PVS seconds | Identical root score and move |
|---|---:|---:|---:|---:|---:|
| 3 | 2,083,252 | 1,591,208 | 2.835 | 2.217 | 36/36 |
| 4 | 24,162,681 | 16,722,110 | 34.607 | 24.267 | 36/36 |

Times sum the engine's per-root elapsed times. At depth three we took the median of two suites per setting in off/on/on/off order. At depth four we ran one suite per setting, on first. PVS used fewer nodes on 34 of the 36 depth-four roots. Overall it saved 30.8% of the depth-four nodes and 29.9% of the elapsed time. Wall times can vary with machine load. [All 216 position searches](../results/search-profile642.tsv)

A separate GCC 15.2.0 `-O2 -pg` build profiled the depth-three full-window suite with GNU gprof 2.46. The lishogi move generator and its single-move emission helper accounted for 1.44 of 2.38 sampled self seconds (60.5%). Sampling and instrumentation limit precision. All 36 profiled roots matched the ordinary binary in move, score, nodes, quiescence nodes and TT cutoffs. The candidate also passed the existing oracle, trajectory and perft checks and 38,381 fixture move round trips.

## Next experiments

1. Freeze the evaluator and play PVS on versus off at 250 ms, with fresh paired openings, a fixed sample and the same rules and clock allowance. Measure points and completed depth. Use a separate opening set for a later comparison against AlphaZero.
2. Specialize move generation at the quiescence frontier. Today each visit builds the full legal list even at the final leaf, where the search needs terminal status and an immediate capture of the remaining enemy royals before using static evaluation. Test against the full generator on lion double captures, captures on the intermediate square, return moves, two royals, baring, stalemate and repetition. At interior quiescence nodes preserve all replies in threatened and low-material positions.
3. With search fixed, train a positional correction on top of the same material prior. Compare sibling moves labelled by deeper search, stratify by phase, and keep entire trajectories together in the splits. Include an identical-architecture value-only control. Gate candidate selection on exported move ranking, inference cost and fresh paired games.

## Reproduce

Run from the chushogi checkout. The checkout revision was `ea6f874e5cad3ba8ccaf08bd2268a0f4e5a5481d`, the local `research.common.source_digest()` was `7bc03629996fa35c168d6c163f7b5847a2c6de0eb710d91d79dbf5d487d1855a`, and the uninstrumented `ab-lab` SHA-256 was `382f58122d0965ec9b5a8d9501dc137307af8b6edebbff80be95bbdb0276c739`.

```bash
make ab-lab ab-tests
RUN=$(mktemp -d)
NET="$PWD/research/results/material-prior642/candidate.nnue"
python3 - <<'PY' > "$RUN/roots.sfen"
import json
from pathlib import Path
for game in sorted(Path('research/results/move-ranking642').glob('[0-9]*.json')):
    for row in json.loads(game.read_text()):
        print(row['sfen'])
PY
for trial in 1:3:0 2:3:1 3:3:1 4:3:0 1:4:1 2:4:0; do
    IFS=: read -r rep depth pvs <<< "$trial"
    nice -n 15 taskset -c 14 ./ab-lab bench "$depth" 2 "$pvs" "$NET" \
        < "$RUN/roots.sfen" > "$RUN/depth-$depth-run-$rep.tsv"
done
nice -n 15 taskset -c 14 g++ -O2 -g -pg -std=c++17 -pthread -Isrc \
    -o "$RUN/ab-lab-pg" src/{types,position,sfen,usi,movegen,status}.cpp \
    src/ab/{state,search,solve}.cpp research/lab.cpp
(cd "$RUN" && nice -n 15 taskset -c 14 ./ab-lab-pg bench 3 2 0 "$NET" \
    < roots.sfen > profile.tsv && gprof -b -p ./ab-lab-pg gmon.out > flat.txt)
./ab-tests "$NET"
```
