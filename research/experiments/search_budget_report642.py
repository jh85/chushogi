"""Audit the assigned arms, referee-replay a completed match, and compare paired openings."""
from collections import Counter
import gzip
import json
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

import search_budget642 as study
import budget_game642 as worker
from common import save, sha
from wide_objective_match_report642 import tally

read = study.read


def archive_games(directory):
    with gzip.open(directory/'games.json.gz', 'rt') as stream:
        return json.load(stream)['primary']['games']


def collect(cfg, dest):
    games, dispatches = [], []
    if cfg['driver'] != sha(study.__file__) or cfg['files'][study.WORKER] != sha(worker.__file__):
        raise ValueError('Registered runner changed')
    protocol = sha(dest/'config.json')
    if any(sha(study.SNAP/n) != expected for n,expected in cfg['files'].items()):
        raise ValueError('Frozen runtime changed')
    old = read(study.previous.OUT/'1000/config.json')
    expected_rows = [dict(r, first_challenger_side=1-r['first_narrow_side']) for r in old['openings']]
    if cfg['openings'] != expected_rows or len({r['source_pair'] for r in expected_rows}) != cfg['pairs']:
        raise ValueError('Unmatched opening schedule')
    for row in cfg['openings']:
        i = row['pair']
        folder = study.RUN/cfg['label']/'pairs'/f'{i:04d}'
        dispatch = read(folder/'dispatch.json')
        core = dispatch['core']
        if (core not in cfg['cores'] or read(folder/'config.json') != worker.receipt(cfg, row, protocol, core)):
            raise ValueError(f'Worker configuration mismatch at pair {i}')
        paths = [folder/f'game-{s}.json' for s in (0,1)]
        if read(folder/'summary.json') != dict(pair=i, games=[sha(p) for p in paths]):
            raise ValueError(f'Game receipt mismatch at pair {i}')
        dispatches.append(dispatch)
        for color, path in enumerate(paths):
            g = read(path)
            if ((g['pair'], g['side_a'], g['moves'][:g['opening']]) != (i, color, row['moves'])
                    or len(g['trace']) != len(g['moves'])-g['opening']+int(g['reason']=='resign')):
                raise ValueError(f'Color, opening or trace mismatch in {path}')
            for ply, turn in enumerate(g['trace'], g['opening']):
                arm = cfg['challenger'] if ply%2 == color else cfg['control']
                if (turn['kind'], turn['budget']) != (arm['kind'], arm['value']):
                    raise ValueError(f'Wrong arm budget in {path} at ply {ply}')
                if turn['nodes'] < 0 or (arm['kind'] == 'nodes' and turn['nodes'] > arm['value']):
                    raise ValueError(f'Node budget exceeded in {path}')
            if cfg['challenger']['kind'] == 'nodes' and g['reason'] == 'time':
                raise ValueError('A watchdog failure cannot be scored')
            games.append(dict(g, opening_seed=row['seed'], fit_seed=row['fit_seed'], source_pair=row['source_pair'],
                              cpu=core))
    last = max(p.stat().st_mtime for p in (study.RUN/cfg['label']).glob('pairs/*/game-*.json'))
    return games, last-min(d['unix'] for d in dispatches), dispatches


def matched_scores(cfg, games):
    def index(records, swap=False):
        return {(g['source_pair'], 1-g['side_a'] if swap else g['side_a']):
                1-g['score'] if swap else g['score'] for g in records}

    current = index(games)
    if cfg['label'] == 'self-250':
        control = current
    elif cfg['label'].startswith('self-'):
        d = study.OUT/'self-250'
        if sha(d/'games.json.gz') != read(d/'summary.json')['archive']:
            raise ValueError('Changed self-play control')
        control = index(archive_games(d))
    else:
        d = study.previous.SOURCE
        if sha(d/'games.json.gz') != cfg['baseline_archive']:
            raise ValueError('Changed historical control')
        control = index((dict(g, source_pair=g['pair']) for g in archive_games(d)), swap=True)
    strata = {}
    for row in cfg['openings']:
        keys = [(row['source_pair'], color) for color in (0,1)]
        pair = [sum(source[k] for k in keys)/2 for source in (control,current)]
        strata.setdefault((row['fit_seed'], row['first_challenger_side']), []).append(pair)
    if len(current) != 144 or len(strata) != 6 or {len(s) for s in strata.values()} != {12}:
        raise ValueError('Incomplete registered sample')
    cells = [np.asarray(v) for _,v in sorted(strata.items())]
    rng = np.random.default_rng(cfg['bootstrap'])
    samples = []
    for start in range(0, cfg['resamples'], 500):
        batch = min(500, cfg['resamples']-start)
        samples.append(np.mean([v[rng.integers(len(v), size=(batch,len(v)))].mean(1) for v in cells],axis=0))
    draws = np.concatenate(samples)
    ref, now = np.mean(cells, axis=(0,1))
    return dict(score=float(now), reference=float(ref), delta=float(now-ref),
                score95=np.quantile(draws[:,1],[.025,.975]).tolist(),
                delta95=np.quantile(draws[:,1]-draws[:,0],[.025,.975]).tolist())


def diagnostics(cfg, games):
    result = {}
    for name in ('challenger','control'):
        turns = [t for g in games for i,t in enumerate(g['trace'],g['opening'])
                 if (i%2 == g['side_a']) == (name=='challenger')]
        nodes = [t['nodes'] for t in turns]
        micros = [t['us'] for t in turns]
        arm = cfg[name]
        stats = dict(decisions=len(turns), median_nodes=statistics.median(nodes), mean_nodes=statistics.mean(nodes),
                     median_ms=statistics.median(micros)/1000, mean_ms=statistics.mean(micros)/1000,
                     nps=sum(nodes)*1e6/sum(micros), decision_hours=sum(micros)/3.6e9,
                     median_depth=statistics.median(t['depth'] for t in turns),
                     depth_counts=dict(Counter(t['depth'] for t in turns)),
                     median_qnodes=statistics.median(t['qnodes'] for t in turns),
                     median_guardnodes=statistics.median(t['guardnodes'] for t in turns),
                     time_losses=sum(g['reason']=='time' and g['score']==int(name=='control') for g in games))
        if arm['kind'] == 'nodes':
            stats['decisions_at_cap'] = nodes.count(arm['value'])
            stats['at_cap_fraction'] = stats['decisions_at_cap']/len(turns)
            stats['max_nodes'] = max(nodes)
        result[name] = stats
    return result


def symmetry(games):
    splits = []
    for a,b in zip(games[::2], games[1::2]):
        for ply,(ma,mb) in enumerate(zip(a['moves'],b['moves'])):
            if ma != mb:
                pos = ply-a['opening']
                ta,tb = a['trace'][pos],b['trace'][pos]
                splits.append((pos, ta['depth'] != tb['depth'], ta['nodes'] != tb['nodes']))
                break
    return dict(pairs_with_different_moves=len(splits),
                differing_depth_at_first_split=sum(x[1] for x in splits),
                differing_nodes_at_first_split=sum(x[2] for x in splits),
                median_common_played_plies=statistics.median(x[0] for x in splits) if splits else None)


def write_report():
    lines = ['# Search time and equal-node matches', '',
             'Each condition uses 72 paired openings and three training seeds. Wins, draws and losses '
             'belong to the challenger. Half-point draw scores and changes have opening-paired, '
             'seed- and color-stratified 95% intervals. The width-16 time-odds reference is the '
             'played 250/250 self-match. For the cross-width matches, the reference is the wider '
             'model’s 30.9% score on the same openings at 250/250 ms.', '',
             '| Challenger vs control | W–D–L | Challenger score (95% interval) | Change from reference in points (95% interval) |',
             '|---|---:|---:|---:|']
    names = {f'self-{ms}':f'16 @ {ms:,} ms vs 16 @ 250 ms' for ms in study.CLOCKS}
    names.update({'equal-nodes':'1,024 vs 16, each at 170,000 nodes',
                  'time-handicap':'1,024 @ 700 ms vs 16 @ 250 ms'})
    rows = []
    for label, name in names.items():
        dest = study.OUT/label
        path = dest/'summary.json'
        if not path.exists():
            continue
        r = read(path)
        rows.append((label,name,r))
        s,x = r['primary'],r['comparison']
        lo,hi = x['score95']
        dlo,dhi = x['delta95']
        delta = 'reference' if label=='self-250' else f"{100*x['delta']:+.1f} ({100*dlo:+.1f}, {100*dhi:+.1f})"
        lines.append(f"| {name} | {s['wins']}–{s['draws']}–{s['losses']} | "
                     f"{s['score']:.1%} ({lo:.1%}, {hi:.1%}) | {delta} |")
    lines += ['', '## Measured search per move', '',
              'Entries show challenger / control medians. All played games count.', '',
              '| Match | Nodes | Milliseconds | Completed plies | Time forfeits |',
              '|---|---:|---:|---:|---:|']
    for label,name,r in rows:
        a,b = r['play']['challenger'],r['play']['control']
        lines.append(f"| {name} | {a['median_nodes']:,.0f} / {b['median_nodes']:,.0f} | "
                     f"{a['median_ms']:.1f} / {b['median_ms']:.1f} | {a['median_depth']:g} / "
                     f"{b['median_depth']:g} | {a['time_losses']} / {b['time_losses']} |")
    for label,name,r in rows:
        if label=='equal-nodes':
            a,b=r['play']['challenger'],r['play']['control']
            lines += ['', f"Width 1,024 reached the node cap on {a['at_cap_fraction']:.2%} of moves "
                      f"and width 16 on {b['at_cap_fraction']:.2%}. Both had the same cap. Early "
                      "search termination was allowed. Per-node cost and the trees visited can differ."]
    for label,name,r in rows:
        if label == 'self-250' and 'symmetry' in r:
            z = r['symmetry']
            lines += ['', f"In the 250/250 self-match the identical configurations had nearly equal "
                      f"median search counts. The challenger scored {r['primary']['score']:.1%}. In "
                      f"{z['pairs_with_different_moves']} of 72 pairs the games chose different moves. "
                      f"In {z['differing_depth_at_first_split']} of those pairs the engines completed "
                      "different depths at the first differing move. The measured symmetry-control "
                      "score is the reference for the other self-matches."]
    lines += ['', 'Both arms used the frozen teacher-642 epoch-32 value-plus-ranking networks on a '
              'Ryzen 9 9955HX, with one search thread, no GPU and lishogi rules. The 1,000/250 self-play '
              'contrast and the strict equal-node comparison were specified as primary. The other '
              'intervals are exploratory and pointwise. Each completed condition directory contains '
              'its protocol, verified games, search traces and per-seed scores. '
              '[Study design and commands](../../experiments/search-budget642.md)']
    report = study.OUT/'REPORT.md'
    tmp = report.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(report)


def main(label):
    dest = study.OUT/label
    cfg = read(dest/'config.json')
    games, elapsed, dispatches = collect(cfg, dest)
    primary = tally(games)
    comparison = matched_scores(cfg,games)
    if not np.isclose(primary['score'],comparison['score']):
        raise ValueError('Grouped scores differ from raw outcomes')
    archive = dest/'games.json.gz'
    tmp = dest/'pending.gz'
    with tmp.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as stream:
        stream.write(json.dumps(dict(primary=dict(config=dict(pairs=cfg['pairs'], side_a='challenger',
                                protocol=sha(dest/'config.json')), games=games, summary=primary)),
                                separators=(',',':')).encode())
    replay = subprocess.check_output([sys.executable, 'tests/ab_replay.py', str(tmp)], cwd=study.SNAP, text=True)
    tmp.replace(archive)
    by_seed = {s:tally([g for g in games if g['fit_seed']==s]) for s in cfg['training_seeds']}
    summary = dict(primary=primary, comparison=comparison, play=diagnostics(cfg,games),
                by_seed=by_seed, elapsed_seconds=elapsed, archive=sha(archive), protocol=sha(dest/'config.json'),
                replay=replay.strip(), reporter=sha(__file__),
                dispatch=dict(cores=dict(Counter(d['core'] for d in dispatches)),
                              median_foreign_busy_cpus=statistics.median(d['foreign_busy_cpus'] for d in dispatches),
                              max_foreign_busy_cpus=max(d['foreign_busy_cpus'] for d in dispatches)))
    if label == 'self-250':
        summary['symmetry'] = symmetry(games)
    save(dest/'summary.json', summary)
    write_report()
    print(label, replay.strip(), 'challenger score', primary['score'], comparison['score95'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
