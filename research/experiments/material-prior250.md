# Material-prior NNUE against handcrafted alpha-beta at 250 ms

The frozen candidate combines the handcrafted material and advancement terms with a learned correction bounded by 142.19 centipawns before rounding. Its SHA-256 is `25de32eb8339250d7ddef89d27ee55dec60adacb402b00cb95de7228247692e3`. The opponent uses the same alpha-beta binary with the handcrafted evaluator. Earlier pilots scored 60.4% at depth 2 and 56.3% at 24 ms per move. [Pilot results and network construction](material-prior642.md)

## Fixed design

Play both colors of 240 fresh ten-ply legal openings, seeds 1094200–1094439. The runner screens the resulting boards for duplicates against the 642 distillation openings, earlier teacher and width comparisons, move-ranking audit, and fixed-depth and 24 ms material-prior pilots. Before the first game it records the full suite, hashes, analysis method and sample size. All 480 games count. [Match manifest](../results/material-prior642-250/config.json)

Both players get 250 ms per move with a common 40 ms scheduling allowance. The referee enforces the lishogi board results, fourfold repetition and a 1,000-ply draw cap. A late reply forfeits. There is no material adjudication or score-based resignation. Search uses one thread, quiescence depth 2, advancement 2 and PVS off.

Twelve games can run simultaneously on the Ryzen 9 9955HX. Each game, its players and its referee share one physical core. Workers are pinned to logical CPUs 4–15 at nice level 10. CPUs 0–3 and all SMT partners are unassigned by the experiment. The live tournament client retained its normal priority and original affinity. The jobs share package power and caches. There is no GPU or engine-specific memory quota.

Score an opening by averaging its two game results, counting a win as 1 and a draw as 0.5. The primary two-sided 95% percentile bootstrap interval resamples whole opening pairs 50,000 times with seed 20261124. An interval wholly above or below 50% supports the corresponding player at this clock. An interval including 50% leaves the ordering unresolved. Report a two-sided paired Hoeffding interval as a conservative sensitivity check. The short-clock pilot's pair-score standard deviation of 0.393 gives an estimated 95% half-width of about five percentage points at 240 pairs. Realized precision depends on the new games.

## Run, resume and inspect

Run these commands from the chushogi directory. The driver saves each game atomically and holds a lock to prevent simultaneous runs. To resume an interrupted run, use the same run command. It verifies the manifests and reuses completed games.

```sh
python3 research/experiments/material_prior250.py --status
nice -n 10 /tmp/chu-research-env/bin/python -u research/experiments/material_prior250.py
```

On this host the driver runs in the detached tmux session `material-prior642-250` and writes progress to `research/runs/material-prior642-250/driver.log`. At completion it checks each game's opening and worker configuration, replays the full archive through the frozen referee, and writes `REPORT.md`, `summary.json` and `games.json.gz` under `research/results/material-prior642-250/`.

During the startup check the first worker manifests exposed an absolute runner path where the collector expected a relative path. We corrected that check and restarted the driver, retaining the one completed game and restarting unfinished ones. The two recorded configurations differ only in driver hash. The openings, engine binaries, network, clocks, allocation and statistical design are identical. [Initial manifest](../results/material-prior642-250/config-initial.json)
