"""Replay the paired width match and report seed-stratified strength and search speed."""
from collections import Counter
from contextlib import closing
import gzip
import json
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
import joint_width_match642 as study
from common import save, sha
from wide_objective_match_report642 import tally

OUT,RUN,SNAP = study.OUT,study.RUN,study.SNAP


def collect(cfg):
    if cfg['driver']!=sha(study.__file__) or any(sha(SNAP/n)!=d for n,d in cfg['files'].items()):
        raise ValueError('snapshot differs from registered match')
    games,dispatches=[],[]
    positions,seeds=set(),set()
    first=Counter()
    confighash=sha(OUT/'config.json')
    with closing(study.Player(str(SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        for i,row in enumerate(cfg['openings']):
            seed=row['fit_seed']
            if (row['pair'],seed,row['first_narrow_side'])!=(i,study.SEEDS[i%3],(i//3)%2):
                raise ValueError('seed or color imbalance')
            moves,_=study.opening(ref,10,row['seed'])
            sfen=ref.cmd('sfen','sfen')
            key=study.corpus.key(sfen)
            if moves!=row['moves'] or sfen!=row['sfen'] or key in positions or row['seed'] in seeds:
                raise ValueError('opening identity or uniqueness check failed')
            positions.add(key)
            seeds.add(row['seed'])
            first[seed,row['first_narrow_side']]+=1
            d=study.folder(i)
            block=study.read(d/'config.json')
            dispatch=study.read(d/'dispatch.json')
            names=['chushogi-gen','research/paired_native_game.py','research/match.py','research/common.py','az/eval_match.py']
            for w in cfg['engines']:
                names.extend((cfg['engines'][w],cfg['networks'][w][str(seed)]))
            expected=dict(protocol=confighash,pair=i,core=dispatch['core'],files={n:cfg['files'][n] for n in names},
                          fit_seed=seed,engines=cfg['engines'],options=cfg['options'],ms=cfg['ms'],
                          grace_ms=cfg['grace_ms'],rules=cfg['rules'],opening_seed=row['seed'])
            if block!=expected or dispatch['core'] not in cfg['cores']:
                raise ValueError(f'wrong binary, weights or clock at pair {i}')
            paths=[d/f'game-{c}.json' for c in (0,1)]
            if study.read(d/'summary.json')!=dict(pair=i,games=[sha(p) for p in paths]):
                raise ValueError('completed pair receipts differ')
            for color,path in enumerate(paths):
                g=study.read(path)
                if (g['pair'],g['side_a'],g['opening'],g['moves'][:10])!=(i,color,10,moves):
                    raise ValueError('incorrect color reversal or opening')
                if len(g['trace'])!=len(g['moves'])-10+int(g['reason']=='resign') or g['score'] not in (0,.5,1):
                    raise ValueError('invalid clock trace or score')
                games.append(dict(g,fit_seed=seed,opening_seed=row['seed'],cpu=block['core']))
            dispatches.append(dispatch)
    if len(positions)!=cfg['pairs'] or set(first.values())!={40} or len(first)!=6:
        raise ValueError('incomplete schedule')
    return games,dispatches


def result(games,cfg):
    stats=tally(games)
    strata=[]
    stats['by_seed']={}
    for s in cfg['training_seeds']:
        sub=[g for g in games if g['fit_seed']==s]
        stats['by_seed'][str(s)]=tally(sub)
        strata.append(np.array([g['score'] for g in sub]).reshape(-1,2).mean(1))
    if any(len(group)!=80 for group in strata):
        raise ValueError('wrong sample size')
    rng=np.random.default_rng(cfg['bootstrap'])
    samples=[]
    for _ in range(cfg['resamples']//500):
        samples.extend(np.mean([rng.choice(g,(500,len(g))).mean(1) for g in strata],axis=0))
    if len(samples)!=cfg['resamples'] or not np.isclose(np.mean(strata),stats['score']):
        raise ValueError('stratification mismatch')
    stats['paired95']=np.quantile(samples,[.025,.975]).tolist()
    return stats


def diagnostics(games):
    play={}
    for narrow,width in [(True,'16'),(False,'1024')]:
        turns=[t for g in games for i,t in enumerate(g['trace'],g['opening']) if (i%2==g['side_a'])==narrow]
        micros=sum(t['us'] for t in turns)
        depths=[t['depth'] for t in turns]
        nodes=[t['nodes'] for t in turns]
        play[width]=dict(completed_decisions=len(turns),decision_hours=micros/3.6e9,
            median_ms=statistics.median(t['us'] for t in turns)/1000,median_nodes=statistics.median(nodes),
            nodes_per_second=sum(nodes)*1e6/micros,median_depth=statistics.median(depths),
            depth_at_least_four=sum(d>=4 for d in depths)/len(depths),depth_counts=dict(Counter(depths)),
            time_losses=sum(g['reason']=='time' and g['score']==int(not narrow) for g in games))
    return play


def write_report(r):
    a,b=r['play']['16'],r['play']['1024']
    x=r['primary'];lo,hi=x['paired95']
    verdict=('The interval favors the 16-channel player.' if lo>.5 else
             'The interval favors the 1,024-channel player.' if hi<.5 else
             'The interval includes 50%, leaving the strength ordering unresolved.')
    rows=[]
    for s in study.SEEDS:
        z=x['by_seed'][str(s)]
        rows.append(f"| {s} | {z['pairs']} | {z['wins']} | {z['draws']} | {z['losses']} | {z['score']:.2%} |")
    lines='\n'.join(rows)
    memory=''
    if 'sampled_memory' in r:
        mem=r['sampled_memory']['median_mib']
        memory=f" A live process sample measured median resident-memory high-water marks of {mem['16']:.1f} MiB at width 16 and {mem['1024']:.1f} MiB at width 1,024."
    text=f"""# Width 16 against width 1,024 at 250 ms per move

The 16-channel NNUE scored **{x['score']:.2%}** with **{x['wins']} wins, {x['draws']} draws and {x['losses']} losses** in 480 games. Its 95% interval was **{lo:.2%} to {hi:.2%}**, resampling the 240 color-reversed opening pairs within training seed. {verdict} All 480 games passed referee replay. [Verified results](summary.json) · [Full games and move traces](games.json.gz)

| Matched training seed | Opening pairs | Width-16 wins | Draws | Width-16 losses | Width-16 score |
|---:|---:|---:|---:|---:|---:|
{lines}

Width 16 scored {x['by_color']['sente']:.2%} as sente and {x['by_color']['gote']:.2%} as gote. It won, split and lost {x['pair_wtl'][0]}, {x['pair_wtl'][1]} and {x['pair_wtl'][2]} opening pairs. Each opening was assigned to one of three matched seed pairs. Each width played sente in the first game on 40 openings per seed. The interval describes variation across openings for these six frozen exports. [Prespecified design](../../experiments/joint-width-match642.md) · [Openings, hashes and settings](config.json)

## Search under the clock

| Measured statistic | 16 channels | 1,024 channels |
|---|---:|---:|
| Median reported nodes per decision | {a['median_nodes']:,.0f} | {b['median_nodes']:,.0f} |
| Reported nodes per elapsed decision second | {a['nodes_per_second']:,.0f} | {b['nodes_per_second']:,.0f} |
| Median completed depth in plies | {a['median_depth']} | {b['median_depth']} |
| Decisions completing at least four plies | {a['depth_at_least_four']:.1%} | {b['depth_at_least_four']:.1%} |
| Median elapsed ms per decision | {a['median_ms']:.1f} | {b['median_ms']:.1f} |
| Time forfeits | {a['time_losses']} | {b['time_losses']} |

The players searched live game positions on opposite sides, so their node counts reflect evaluation cost and the trees each chose to explore. Scored play spanned {r['elapsed_seconds']/60:.1f} minutes, with {a['decision_hours']+b['decision_hours']:.2f} aggregate hours in completed search decisions. Each game used one physical core of a Ryzen 9 9955HX, one search thread per player, and no GPU. The two already-graded native builds used their respective compiled accumulator sizes, a fixed 131,072-entry transposition table and OS-managed memory.{memory} QDepth was 2, Advance 2 and RootGuardNodes 2,000. PVS and FastQLeaf were off. Each player received 250 ms per move and a 40 ms scheduling grace. The lishogi referee checked terminal results, fourfold repetition and the 1,000-ply limit. Resignations and time forfeits were counted as losses.

Both arms used epoch-32 value-plus-ranking models trained on the same expanded iteration-642 corpus with the same batch order per seed, precision and physical residual cap. Teacher 742 is registered for future training. This match measures these frozen models at this clock and on this hardware. [Training, validation and fit costs](../double-games642/REPORT.md)

## Reproduction

From the chushogi repository root on the Ryzen machine, run the following commands. The driver verifies the frozen files, resumes completed game receipts and replays the final archive. Independent elapsed-time replications should use a separate run directory or checkout.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /tmp/chu-research-env/bin/python -u research/experiments/joint_width_match642.py
/tmp/chu-research-env/bin/python research/experiments/joint_width_match642.py --status
```
"""
    (OUT/'REPORT.md').write_text(text)


def main():
    cfg=study.read(OUT/'config.json')
    games,dispatches=collect(cfg)
    primary=result(games,cfg)
    archive=OUT/'games.json.gz'
    tmp=OUT/'pending.gz'
    with tmp.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as stream:
        stream.write(json.dumps(dict(primary=dict(config=dict(pairs=cfg['pairs'],side_a='16',protocol=sha(OUT/'config.json')),
                                                   games=games,summary=primary)),separators=(',',':')).encode())
    subprocess.run([sys.executable,'tests/ab_replay.py',str(tmp)],cwd=SNAP,check=True)
    tmp.replace(archive)
    z=dict(protocol=sha(OUT/'config.json'),archive=sha(archive),report_driver=sha(__file__),
           tally_source=sha(Path(__file__).with_name('wide_objective_match_report642.py')),
           primary=primary,play=diagnostics(games),
           elapsed_seconds=max(p.stat().st_mtime for p in RUN.glob('pairs/*/game-*.json'))-min(d['unix'] for d in dispatches),
           pairs_by_core=dict(Counter(d['core'] for d in dispatches)))
    sample=RUN/'memory-sample.json'
    if sample.exists():
        m=study.read(sample)
        z['sampled_memory']=dict(unix=m['unix'],method=m['source'],counts={k:len(v) for k,v in m['by_width'].items()},
                                 median_mib={k:statistics.median(v)/1024 for k,v in m['by_width'].items()})
    save(OUT/'summary.json',z)
    write_report(z)
    print('Verified primary 16-channel score',primary['score'],primary['paired95'],flush=True)


if __name__=='__main__':
    main()
