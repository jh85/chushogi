"""Verify one completed width/clock match and estimate the opening-paired change."""
from collections import Counter, defaultdict
from contextlib import closing
import gzip
import json
import statistics
from pathlib import Path
import subprocess
import sys

import numpy as np

import joint_width_clock642 as study
from joint_width_match_report642 import diagnostics
from wide_objective_match_report642 import tally
from common import save, sha

read = study.baseline.read


def controls(cfg):
    original = read(study.SOURCE/'config.json')
    source = study.SOURCE/'games.json.gz'
    if (sha(source) != cfg['source_archive'] or sha(study.SOURCE/'config.json') != cfg['source_protocol']
            or study.sample(original['openings']) != cfg['openings']):
        raise ValueError('Historical archive or selected openings changed')
    fixed = ('engines', 'networks', 'files', 'options', 'grace_ms', 'fit', 'cap', 'rules',
             'occurrences', 'cores', 'threads', 'widths', 'training_seeds')
    if any(cfg[k] != original[k] for k in fixed):
        raise ValueError('Clock comparison changed a fixed playing or training setting')
    with gzip.open(source, 'rt') as f:
        primary = json.load(f)['primary']
    index = {(g['pair'], g['side_a']): g for g in primary['games']}
    if len(index) != original['pairs'] * 2:
        raise ValueError('Historical archive missing paired games')
    games = []
    for row in cfg['openings']:
        for side in (0, 1):
            game = index[row['source_pair'], side]
            if (game['opening_seed'], game['fit_seed'], game['moves'][:game['opening']]) != (
                    row['seed'], row['fit_seed'], row['moves']):
                raise ValueError('Historical game does not match its assigned color or opening')
            games.append(game)
    return games


def collect(cfg, ms):
    protocol = sha(study.OUT/str(ms)/'config.json')
    if cfg['ms'] != ms or any(sha(study.SNAP/n) != d for n, d in cfg['files'].items()):
        raise ValueError('Runtime snapshot or clock mismatch')
    games, dispatches = [], []
    with closing(study.baseline.Player(str(study.SNAP/'chushogi-gen'), '')) as ref:
        ref.cmd('rules '+cfg['rules'], 'ok')
        for i, row in enumerate(cfg['openings']):
            d = study.RUN/str(ms)/'pairs'/f'{i:04d}'
            block, dispatch = read(d/'config.json'), read(d/'dispatch.json')
            moves, _ = study.baseline.opening(ref, len(row['moves']), row['seed'])
            if row['pair'] != i or row['moves'] != moves or row['sfen'] != ref.cmd('sfen','sfen'):
                raise ValueError(f'Opening mismatch in pair {i}')
            runtime = ['chushogi-gen', 'research/paired_native_game.py', 'research/match.py',
                       'research/common.py', 'az/eval_match.py']
            for width in cfg['engines']:
                runtime.extend((cfg['engines'][width], cfg['networks'][width][str(row['fit_seed'])]))
            expected = dict(protocol=protocol, pair=i, core=dispatch['core'], fit_seed=row['fit_seed'],
                            files={n: cfg['files'][n] for n in runtime}, engines=cfg['engines'],
                            options=cfg['options'], ms=ms, grace_ms=cfg['grace_ms'], rules=cfg['rules'],
                            opening_seed=row['seed'])
            if expected != block or dispatch['core'] not in cfg['cores']:
                raise ValueError(f'Worker receipt mismatch in pair {i}')
            paths = [d/f'game-{side}.json' for side in (0, 1)]
            if read(d/'summary.json') != dict(pair=i, games=[sha(p) for p in paths]):
                raise ValueError(f'Completed game digests differ in pair {i}')
            for side, path in enumerate(paths):
                g = read(path)
                if (g['pair'], g['side_a'], g['moves'][:g['opening']]) != (i, side, moves):
                    raise ValueError(f'Paired game mismatch in {path}')
                if len(g['trace']) != len(g['moves']) - g['opening'] + int(g['reason'] == 'resign'):
                    raise ValueError(f'Incomplete move diagnostics in {path}')
                games.append(dict(g, source_pair=row['source_pair'], opening_seed=row['seed'],
                                  fit_seed=row['fit_seed'], cpu=block['core']))
            dispatches.append(dispatch)
    return games, dispatches



def opening_search(games):
    turns = defaultdict(list)
    for game in games:
        if game['trace']:
            width = '16' if game['opening'] % 2 == game['side_a'] else '1024'
            turns[width].append(game['trace'][0])
    result = {}
    for width, roots in turns.items():
        result[width] = dict(roots=len(roots), median_nodes=statistics.median(t['nodes'] for t in roots),
                             median_depth=statistics.median(t['depth'] for t in roots),
                             depth_counts=dict(Counter(t['depth'] for t in roots)))
    return result


def wider(games):
    scores = [1-g['score'] for g in games]
    return dict(wins=scores.count(1), draws=scores.count(.5), losses=scores.count(0),
                games=len(scores), score=sum(scores)/len(scores))


def compare(rows, short, long, cfg):
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        both = [games[2*i:2*i+2] for games in (short, long)]
        if any([g['side_a'] for g in pair] != [0, 1] for pair in both):
            raise ValueError('Both colors required at both clocks')
        strata[row['fit_seed'], row['first_narrow_side']].append([wider(pair)['score'] for pair in both])
    if len(strata) != 6 or {len(v) for v in strata.values()} != {study.PER_CELL}:
        raise ValueError('Incorrect bootstrap strata')
    cells = [np.array(v) for _, v in sorted(strata.items())]
    rng = np.random.default_rng(cfg['bootstrap'])
    replicates = []
    for start in range(0, cfg['resamples'], 500):
        batch = min(500, cfg['resamples']-start)
        reps = [cell[rng.integers(len(cell), size=(batch,len(cell)))].mean(axis=1) for cell in cells]
        replicates.append(np.mean(reps, axis=0))
    boot = np.concatenate(replicates)
    short_result, long_result = wider(short), wider(long)
    interval = lambda values: np.quantile(values, [.025,.975]).tolist()
    short_result['paired95'], long_result['paired95'] = [interval(col) for col in boot.T]
    return dict(short=short_result, long=long_result, delta=long_result['score']-short_result['score'],
                delta95=interval(boot[:, 1]-boot[:, 0]),
                by_seed={seed: dict(short=wider([g for g in short if g['fit_seed']==seed]),
                                    long=wider([g for g in long if g['fit_seed']==seed]))
                         for seed in cfg['training_seeds']})


def write_report():
    lines = ['# Does width 1,024 gain strength with longer searches?', '',
             'Scores are from the 1,024-channel player’s perspective. Each row uses the same 72 '
             'openings, both colors and all three matched training seeds. The change is relative '
             'to the 250 ms games on those exact openings. Intervals resample whole openings across '
             'both clocks, within seed and first-game color.', '',
             '| ms/move | Wide W–D–L | Wide score (95% interval) | Change in percentage points (95% interval) | Median nodes, 16 / 1,024 | Time losses, 16 / 1,024 |',
             '|---:|---:|---:|---:|---:|---:|']
    reference = read(study.OUT/'historical.json')
    entries = [(250, reference['wide'], reference['play'], 'reference')]
    for ms in study.CLOCKS:
        path = study.OUT/str(ms)/'summary.json'
        if not path.exists():
            continue
        result = read(path)
        comp = result['wide']
        if comp['short'] != reference['wide']:
            raise ValueError('Different historical reference across clocks')
        dlo,dhi = comp['delta95']
        change = f"{100*comp['delta']:+.1f} ({100*dlo:+.1f}, {100*dhi:+.1f})"
        entries.append((ms, comp['long'], result['play'], change))
    for clock, entry, play, change in entries:
        a,b = play['16'],play['1024']
        lo,hi = entry['paired95']
        lines.append(f"| {clock:,} | {entry['wins']}–{entry['draws']}–{entry['losses']} | "
                     f"{entry['score']:.1%} ({lo:.1%}, {hi:.1%}) | {change} | "
                     f"{a['median_nodes']:,.0f} / {b['median_nodes']:,.0f} | "
                     f"{a['time_losses']} / {b['time_losses']} |")
    primary_path = study.OUT/'1000/summary.json'
    if primary_path.exists():
        primary = read(primary_path)['wide']
        low, high = primary['delta95']
        score_lo, score_hi = primary['long']['paired95']
        change = ('The interval for change favors the wider model gaining ground.' if low > 0
                  else 'The interval for change favors a larger deficit for the wider model.' if high < 0
                  else 'The interval for change includes zero, so the direction of the clock effect is unresolved.')
        leader = ('Width 16 led at one second.' if score_hi < .5 else 'Width 1,024 led at one second.'
                  if score_lo > .5 else 'The one-second score interval includes 50%.')
        lines += ['', f'{leader} {change}']
    if len(entries) == len(study.CLOCKS) + 1:
        verified = [read(study.OUT/str(ms)/'summary.json') for ms in study.CLOCKS]
        highest = verified[-1]['wide']
        final = highest['long']
        first_wins_all = all(entry['paired95'][1] < .5 for _, entry, _, _ in entries)
        seed_wins_all = all(cell['long']['score'] < .5 for r in verified for cell in r['wide']['by_seed'].values())
        if first_wins_all and seed_wins_all:
            lines += ['', f"Width 16 won at every tested clock and led for each training seed at each "
                      f"longer clock. At eight seconds width 1,024 scored {final['score']:.1%}. Its "
                      f"change from 250 ms was {100*highest['delta']:+.1f} percentage points "
                      f"(paired 95% interval {100*highest['delta95'][0]:+.1f} to "
                      f"{100*highest['delta95'][1]:+.1f})."]
        games = sum(r['narrow']['games'] for r in verified)
        hours = sum(r['elapsed_seconds'] for r in verified)/3600
        decisions = sum(v['decision_hours'] for r in verified for v in r['play'].values())
        time_losses = sum(r['narrow']['reasons'].get('time', 0) for r in verified)
        lines += ['', f"All {games} new games passed referee replay, with {time_losses} time forfeits. "
                  f"The four new clock settings took {hours:.1f} hours of elapsed play and "
                  f"{decisions:.1f} aggregate hours in completed search decisions. Each player used "
                  "one thread on a Ryzen 9 9955HX CPU. Up to twelve games ran on separate physical "
                  "cores, using lishogi rules and no GPU."]
    lines += ['', '## Search depth and speed', '',
              '| ms/move | Median depth, 16 / 1,024 | Decisions reaching depth 4, 16 / 1,024 | Nodes/s, 16 / 1,024 |',
              '|---:|---:|---:|---:|']
    for ms, _, play, _ in entries:
        a,b = play['16'],play['1024']
        lines.append(f"| {ms:,} | {a['median_depth']:g} / {b['median_depth']:g} | "
                     f"{a['depth_at_least_four']:.1%} / {b['depth_at_least_four']:.1%} | "
                     f"{a['nodes_per_second']:,.0f} / {b['nodes_per_second']:,.0f} |")
    lines += ['', 'Both players also searched the same opening positions, each moving first once. '
              'The per-clock summaries give node counts and completed depths on those roots. This '
              'controls for the different positions the players reach later in each game.']
    lines += ['', 'The prespecified primary comparison is 1,000 versus 250 ms. The 2,000, 4,000 and '
              '8,000 ms comparisons are exploratory, with pointwise intervals. The historical short-clock '
              'games ran earlier on the same host. Results apply to the six frozen teacher-642 '
              'value-plus-ranking exports and this CPU implementation.',
              '', 'Each verified clock directory contains its configuration, search diagnostics by width, '
              'scores by training seed, full game archive and replay receipt. '
              '[Design and reproduction](../../experiments/joint-width-clock642.md)']
    report = study.OUT/'REPORT.md'
    pending = report.with_suffix('.tmp')
    pending.write_text('\n'.join(lines)+'\n')
    pending.replace(report)


def historical():
    cfg = read(study.OUT/str(study.CLOCKS[0])/'config.json')
    games = controls(cfg)
    comparison = compare(cfg['openings'], games, games, cfg)
    if comparison['delta95'] != [0.0, 0.0]:
        raise ValueError('Failed paired-clock identity check')
    save(study.OUT/'historical.json',
         dict(source_archive=cfg['source_archive'], protocol=cfg['source_protocol'],
              subset_protocol=sha(study.OUT/str(study.CLOCKS[0])/'config.json'),
              wide=comparison['short'], play=diagnostics(games), opening_search=opening_search(games)))
    write_report()


def main(ms):
    dest = study.OUT/str(ms)
    cfg = read(dest/'config.json')
    short = controls(cfg)
    games, dispatches = collect(cfg, ms)
    narrow = tally(games)
    tmp = dest/'pending.gz'
    with tmp.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as gz:
        gz.write(json.dumps(dict(primary=dict(config=dict(pairs=cfg['pairs'], side_a='16',
                          protocol=sha(dest/'config.json')), games=games, summary=narrow)),
                          separators=(',',':')).encode())
    replay = subprocess.check_output([sys.executable, 'tests/ab_replay.py', str(tmp)], cwd=study.SNAP, text=True)
    archive = dest/'games.json.gz'
    tmp.replace(archive)
    comparison = compare(cfg['openings'], short, games, cfg)
    elapsed = max(p.stat().st_mtime for p in (study.RUN/str(ms)).glob('pairs/*/game-*.json')) - min(
        d['unix'] for d in dispatches)
    summary = dict(protocol=sha(dest/'config.json'), archive=sha(archive), source_archive=cfg['source_archive'],
                   report_driver=sha(__file__), replay=replay.strip(), wide=comparison, narrow=narrow,
                   play=diagnostics(games), short_play=diagnostics(short), opening_search=opening_search(games),
                   short_opening_search=opening_search(short), elapsed_seconds=elapsed,
                   pairs_by_core=dict(Counter(d['core'] for d in dispatches)))
    save(dest/'summary.json', summary)
    historical()
    print(ms, replay.strip(), 'wide score', comparison['long']['score'], flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--historical':
        historical()
    else:
        main(int(sys.argv[1]))
