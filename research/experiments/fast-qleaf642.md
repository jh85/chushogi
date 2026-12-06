# Quiescence leaf move generation

`FastQLeaf` is an opt-in USI search option. At the quiescence depth cap, when the moving side attacks no enemy royal, the engine stops move generation as soon as it finds a legal move. It then checks the usual board endings and history draw before evaluating. A position in which the mover attacks any enemy royal still gets a full legal move list and last-royal capture scan. Interior quiescence nodes use the existing search. The PVS strength match runs a separate, frozen executable. [Search](../../src/ab/search.cpp) · [Move generator](../../src/movegen.cpp) · [PVS protocol](pvs642-250.md)

Two properties of the repository rules make the shortcut possible. Both possible capture squares of a double move belong to the moving piece's direct destinations. A legal double move also has a legal single move to its first square. An adjacent lion capture is allowed, and a falcon or eagle must satisfy the counter-strike restriction on its first step. A pass or a capture-and-return therefore supplies a single-step witness for move availability. The search falls back to the full generator for geometric attacks even if they ultimately fail to capture the last royal.

Build the player with `make chushogi-ab`. Enable the option over USI with `setoption name FastQLeaf value true` or on player A in the match runner with `--opt-a FastQLeaf=true`. The default is false. The locally built trial executable is `research/runs/fast-qleaf642/chushogi-ab`.

## Validation

The engine tests check availability against the full list and check that a generated capture of either royal triggers the attack predicate. They cover both rule configurations on the fixtures, seed 9185 for 20 random lishogi trajectories, an immobile corner king, a double capture of two royals, falcon/eagle captures on the intermediate square and return, and a forced move reaching its fourth occurrence. The shallow minimax oracle runs with both leaf settings. The 38,381 fixture move round trips, 289 perft cases, 114 JCSA cases and 8,688 move-list cases passed. The new referee and the frozen referee returned the same ordered legal lists on 323 positions per ruleset. The USI stop, fallback and repetition checks passed on the development binary. [Search tests](../../tests/ab_test.cpp)

## Benchmark protocol

Use the same 36 development roots as the search profile. Start each root from its saved SFEN with empty prior repetition history. Search to depths 3 and 4 with the frozen material-prior NNUE, QDepth 2, PVS off and one thread. At each depth run the frozen binary, the development binary with the option off, the development binary with it on, and then reverse the order. Sum per-root wall times and take the median of both runs per setting. Compare every move, score, node count, quiescence count, completed depth and TT cutoff count. Run on Ryzen 9 9955HX CPU 14 at nice level 10 while match workers occupy physical cores 4–11. [Fixture provenance and network](search-profile642.md)

| Depth | Frozen player | New build, off | New build, on | Time saved by enabling the option |
|---|---:|---:|---:|---:|
| 3 | 3.000 s | 2.961 s | 2.505 s | 15.4% |
| 4 | 37.137 s | 36.624 s | 31.078 s | 15.1% |

All 432 position searches matched the frozen search on every checked field except elapsed time. At depth four each setting visited 24,162,681 nodes per suite. A separate depth-three check with PVS enabled also matched the original binary on all 36 roots. The trial used GCC 15.2.0 at `-O2`, development lab SHA-256 `c651df1bf3e8cf62fc7cc969533d631f14b1cfcde63e71b8a8827f385e8c1ece`. These are fixed-work measurements on development games. [Per-position measurements](../results/fast-qleaf642.tsv)

## Match results

FastQLeaf on recorded **506 wins, 56 draws and 462 losses**, earning **534/1,024 points (52.15%)** at 250 ms per move with PVS off. It took more points on 117 opening pairs, split 300 and took fewer on 95. The prespecified paired bootstrap 95% interval was **49.61%–54.69%**. The paired Hoeffding interval was 46.15%–58.15%. Both include 50%, leaving the strength advantage unresolved at this clock. [Verified summary](../results/fast-qleaf642-250/summary.json)

| Search measurement | FastQLeaf on | FastQLeaf off |
|---|---:|---:|
| Median nodes per decision | 216,157 | 204,805 |
| Median completed depth (plies) | 3 | 3 |
| Decisions reaching depth 4 or deeper | 49.2% | 47.8% |
| Decisions reaching depth 5 or deeper | 8.1% | 8.5% |
| Median decision time | 250.040 ms | 250.039 ms |
| Time forfeits | 0 | 0 |

The final report was published at 18:08 EST on November 24, 2026. The eight worker manifests and all 1,024 saved games matched the archive and scheduled openings. A second referee replay verified each game's first terminal ply and outcome. There were 809 last-royal losses, 159 bare-king endings, 29 repetition draws, 26 draws at the ply cap and one other board draw. Recomputing the intervals and search metrics from the archive reproduced the published values. [Game archive and per-move traces](../results/fast-qleaf642-250/games.json.gz)

<a id="proposed-equal-clock-strength-test"></a>

## Scored equal-clock strength test

Use the same development player on both sides (SHA-256 `4af72f2459133c91d0bc3064839cf00a4297f7303940c15af85f2b42e2559b6b`) and the frozen material-prior network. Set `FastQLeaf=true` for A and `FastQLeaf=false` for B. Fix PVS off, QDepth 2, advancement 2, one search thread per side, and 250 ms per move with 40 ms scheduling grace. Use the same lishogi referee, fourfold repetition and 1,000-ply cap as the PVS match. [PVS protocol and results](pvs642-250.md)

Play both colors of 512 ten-ply openings (1,024 games, consecutive seeds 1124200–1124711). All 512 opening boards were distinct and screened against 976 prior boards including the 480 distillation openings, the PVS match and the preflight. Finish the fixed sample before assessing strength. Report FastQLeaf-on W/D/L and mean points with a two-sided 95% opening-pair percentile bootstrap interval (50,000 resamples, seed 1124200) and a paired Hoeffding sensitivity interval. Also report completed depths, decision times and forfeits, and replay every game. An interval spanning 50% leaves the strength ordering unresolved.

For planning, the observed standard deviation of the 160 PVS opening-pair scores was 0.318. At similar variance, 512 pairs give an approximate 95% half-width of 2.8 percentage points. The earlier match took 58 minutes on eight physical cores, implying about three hours at similar game lengths. A separate 24 ms preflight (seed 1124199) exercised both option settings through the match runner. The two color-reversed games replayed to their recorded endings after 155 and 274 plies. They are excluded from scoring.

The scored run started at 15:07 EST on November 24, 2026, in tmux session `chu-fastqleaf642`. Eight workers on physical cores 4–11 of the Ryzen 9 9955HX each play 64 complete opening pairs. They use one CPU thread per player, zero GPUs and OS-managed memory. Each finished game is saved atomically. After the full sample, the driver replays all games through the frozen referee before publishing `games.json.gz` and `summary.json`. [Frozen configuration, openings and file hashes](../results/fast-qleaf642-250/config.json) · [Match driver](fast_qleaf642.py)

To check progress, run this command from the chushogi checkout.

```sh
python3 research/experiments/fast_qleaf642.py --status
```

If interrupted, resume the missing games with `nice -n 10 python3 -u research/experiments/fast_qleaf642.py`.

## Reproduce the fixed-depth benchmark

From the chushogi checkout the following commands reproduce a development suite. For the three-way comparison the locally archived pre-change `ab-lab-frozen` has SHA-256 `382f58122d0965ec9b5a8d9501dc137307af8b6edebbff80be95bbdb0276c739`.

```bash
make ab-lab ab-tests
NET=research/results/material-prior642/candidate.nnue
./ab-tests "$NET"
RUN=$(mktemp -d)
python3 - <<'PY' > "$RUN/roots.sfen"
import json
from pathlib import Path
for game in sorted(Path('research/results/move-ranking642').glob('[0-9]*.json')):
    for row in json.loads(game.read_text()):
        print(row['sfen'])
PY
OLD=research/runs/fast-qleaf642/ab-lab-frozen
for depth in 3 4; do
    for trial in 1:frozen 2:off 3:on 4:on 5:off 6:frozen; do
        case "${trial#*:}" in
            frozen) args=("$OLD" bench "$depth" 2 0 "$NET" 1);;
            off) args=(./ab-lab bench "$depth" 2 0 "$NET" 1 0);;
            on) args=(./ab-lab bench "$depth" 2 0 "$NET" 1 1);;
        esac
        nice -n 10 taskset -c 14 "${args[@]}" < "$RUN/roots.sfen" > "$RUN/$depth-${trial/:/-}.tsv"
    done
done
```
