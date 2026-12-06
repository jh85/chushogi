# Does the sibling-ranking loss improve playing strength?

Play the two already trained 16-unit NNUEs against each other. Both started with the same material-prior export and received the same searched children. One fit also learned to order sibling moves. In the preceding playing test, the value-plus-ranking export scored 57.1% against the older material-prior model at 250 ms. This experiment directly compares the two training objectives for these particular exports. [Training protocol](sibling-train642.md) · [Earlier playing result](../results/sibling-train642/match/REPORT.md)

## Fixed match

Use 400 fresh ten-ply openings, seeds 1214200–1214599, each played with colors reversed. Screen the effective NNUE input against the earlier 642 corpora, the sibling pilot and training/validation roots and children, referee fixtures and prior scored openings. Store each opening's initial moves and exact board in the manifest. Finish all 800 games. Value plus ranking is player A, and a draw earns half a point. Use a two-sided 95% percentile bootstrap from 50,000 resamples of complete opening pairs with seed 1224200. [Openings, engine and network hashes](../results/ranking-ablation642-250/config.json)

Both players use the same frozen alpha-beta executable, a single CPU thread, 250 ms per move, 40 ms scheduling allowance, QDepth 2, advancement 2, and PVS off. The frozen executable predates the optional FastQLeaf shortcut. The lishogi referee checks board endings first and adjudicates fourfold repetition and the 1,000-ply cap as draws. Count time forfeits and resignations. Run one game at a time per physical core on Ryzen 9 9955HX cores 4–15 at nice level 10. No GPU is used. The previous 480-game NNUE match spent 11.67 core-hours making decisions. At the same game lengths, this run would require roughly 19.5 core-hours, or about 1 hour 37 minutes with perfectly balanced lanes, plus setup and variation in game lengths.

## Progress and reproduction

From the chushogi checkout, the first command shows the saved game count or the final result. The second resumes missing games after an interruption. Each finished game is saved atomically. The production tmux session is named `chu-ranking-ablation642`.

```sh
python3 research/experiments/ranking_ablation642.py --status
nice -n 10 taskset -c 4-15 /tmp/chu-research-env/bin/python -u research/experiments/ranking_ablation642.py
```

The driver verifies worker settings, model hashes, opening histories and color assignments, then replays all 800 games through the frozen referee. It publishes the W/D/L, paired interval and game archive under `research/results/ranking-ablation642-250`. [Driver](ranking_ablation642.py)
