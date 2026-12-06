"""Verify paired openings, engine identities, full-game outcomes and seed-stratified scores."""
from collections import Counter
from contextlib import closing
import gzip
import json
import statistics
import subprocess
import sys

import numpy as np
import wide_objective_match642 as study
from common import save,sha

OUT,RUN,SNAP = study.OUT,study.RUN,study.SNAP
read=study.read


def collect(cfg):
    if sha(study.__file__)!=cfg['driver'] or any(sha(SNAP/name)!=digest for name,digest in cfg['files'].items()):
        raise ValueError('unexpected driver or snapshot identity')
    samples={'primary':[], 'initial':[]}
    seen=set()
    n_first=Counter()
    dispatches=[]
    with closing(study.Player(str(SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        for i,row in enumerate(cfg['openings']):
            initial=i<3
            k=i if initial else i-3
            if (row['pair'],row['sample'],row['fit_seed'])!=(i,'initial' if initial else 'primary',study.SEEDS[k%3]):
                raise ValueError('incorrect seed rotation or sample')
            moves,_=study.opening(ref,0 if initial else 10,row['seed'])
            if moves!=row['moves'] or ref.cmd('sfen','sfen')!=row['sfen']:
                raise ValueError('opening did not reproduce')
            if not initial:
                key=study.corpus.key(row['sfen'])
                if key in seen:
                    raise ValueError('reused primary opening')
                seen.add(key)
                n_first[row['fit_seed'],row['first_arm']]+=1
            p=study.folder(i)
            block,dispatch=read(p/'config.json'),read(p/'dispatch.json')
            a,b=study.players(row)
            expected=dict(a=a,b=b,cpu=dispatch['core'],pairs=1,seed=row['seed'],
                          ms=cfg['ms'],grace=cfg['grace_ms'],qdepth=cfg['qdepth'],opening=len(moves),
                          all_openings=True,opt_a=cfg['options'],opt_b=cfg['options'],threads=1,
                          gpu='none',rules='lishogi',occurrences=4,cap=1000,checkpoint=None,cpu_model=cfg['cpu'])
            digests={name:cfg['files'][name] for name in (a,b,'chushogi-ab','chushogi-gen')}
            digests[str(SNAP/'research/match.py')]=cfg['files']['research/match.py']
            if (any(block[x]!=v for x,v in expected.items()) or block['files']!=digests
                    or dispatch['core'] not in cfg['cores'] or block['revision']!=cfg['revision']):
                raise ValueError(f'wrong match config at pair {i}')
            normalized=[]
            runner_scores=[]
            for color in (0,1):
                g=read(p/f'game-0000-{color}.json')
                if (g['pair'],g['opening'],g['moves'][:len(moves)],g['side_a'])!=(0,len(moves),moves,color):
                    raise ValueError(f'game, opening or color mismatch at pair {i}')
                if len(g['trace'])!=len(g['moves'])-len(moves)+int(g['reason']=='resign'):
                    raise ValueError('incorrect number of completed decisions')
                if g['score'] not in (0,.5,1):
                    raise ValueError('invalid game score')
                runner_scores.append(g['score'])
                swapped=row['first_arm']=='joint'
                normalized.append(dict(g,side_a=1-color if swapped else color,score=1-g['score'] if swapped else g['score'],
                                       pair=i,fit_seed=row['fit_seed'],opening_seed=row['seed'],cpu=block['cpu']))
            if sum(runner_scores)/2!=read(p/'summary.json')['score']:
                raise ValueError('runner summary differs from raw games')
            samples[row['sample']].extend(sorted(normalized,key=lambda g:g['side_a']))
            dispatches.append(dispatch)
    if len(seen)!=study.PAIRS or any(n_first[s,a]!=study.PAIRS//6 for s in study.SEEDS for a in ('value','joint')):
        raise ValueError('unequal first-game color balance or missing pairs')
    return samples,dispatches


def tally(games):
    scores=[g['score'] for g in games]
    pair_scores=np.array(scores).reshape(-1,2).mean(axis=1)
    return dict(games=len(scores),pairs=len(pair_scores),wins=scores.count(1),draws=scores.count(.5),
                losses=scores.count(0),score=statistics.mean(scores),by_color={
                c:statistics.mean(scores[i::2]) for i,c in enumerate(('sente','gote'))},
                pair_wtl=[int((pair_scores>.5).sum()),int((pair_scores==.5).sum()),int((pair_scores<.5).sum())],
                reasons=dict(Counter(g['reason'] for g in games)))


def quantify(games,cfg):
    stats=tally(games)
    rng=np.random.default_rng(cfg['bootstrap'])
    strata=[]
    stats['by_seed']={}
    for s in study.SEEDS:
        sub=[g for g in games if g['fit_seed']==s]
        stats['by_seed'][str(s)]=tally(sub)
        scores=np.array([g['score'] for g in sub]).reshape(-1,2).mean(axis=1)
        if len(scores)!=study.PAIRS//3:
            raise ValueError('unbalanced primary sample')
        strata.append(scores)
    estimates=[]
    for _ in range(cfg['resamples']//500):
        by_seed=[rng.choice(x,(500,len(x))).mean(1) for x in strata]
        estimates.extend(np.mean(by_seed,axis=0))
    if len(estimates)!=cfg['resamples'] or not np.isclose(np.mean(strata),stats['score']):
        raise ValueError('incorrect bootstrap count or estimator')
    stats['paired95']=np.quantile(estimates,[.025,.975]).tolist()
    return stats


def diagnostics(games):
    result={}
    for is_value,arm in [(True,'value'),(False,'joint')]:
        turns=[m for g in games for i,m in enumerate(g['trace'],g['opening']) if (i%2==g['side_a'])==is_value]
        micros=sum(t['us'] for t in turns)
        result[arm]=dict(decisions=len(turns),median_depth=statistics.median(t['depth'] for t in turns),
                         median_nodes=statistics.median(t['nodes'] for t in turns),
                         median_ms=statistics.median(t['us'] for t in turns)/1000,decision_hours=micros/3.6e9,
                         nodes_per_second=sum(t['nodes'] for t in turns)*1e6/micros,
                         time_losses=sum(g['reason']=='time' and g['score']==int(not is_value) for g in games))
    return result


def write_report(result):
    p=result['primary']
    lo,hi=p['paired95']
    verdict=('The opening-paired interval favors value-only training.' if lo>.5 else
             'The opening-paired interval favors value-plus-ranking training.' if hi<.5 else
             'The interval includes 50%, leaving the strength ordering unresolved at this clock.')
    initial=result['initial']
    rows=[]
    for s in study.SEEDS:
        r=p['by_seed'][str(s)]
        rows.append(f"| {s} | {r['pairs']} | {r['wins']} | {r['draws']} | {r['losses']} | {r['score']:.2%} |")
    rows='\n'.join(rows)
    a,b=[result['play'][k] for k in ('value','joint')]
    hours=a['decision_hours']+b['decision_hours']
    memory=''
    if 'sampled_engine_memory' in result:
        m=result['sampled_engine_memory']
        memory=f" A live sample of {m['processes']} engine processes had median peak resident memory of {m['median_mib']:.1f} MiB per process at the time of sampling."
    text=f"""# Value-only against value-plus-ranking at 250 ms per move

The value-only wide NNUE scored **{p['score']:.2%}** from {p['wins']} wins, {p['draws']} draws and {p['losses']} losses in 480 games on 240 fresh openings. The 95% opening-paired bootstrap interval was **{lo:.2%} to {hi:.2%}**. {verdict} [Verified results](summary.json) · [Full referee-replayed games](games.json.gz)

| Matched training seed | Opening pairs | Value-only wins | Draws | Value-only losses | Value-only score |
|---:|---:|---:|---:|---:|---:|
{rows}

Each pair used the two frozen epoch-32 exports trained with the same seed, one game per color. The value-only arm scored {p['by_color']['sente']:.2%} as sente and {p['by_color']['gote']:.2%} as gote. It won, split and lost {p['pair_wtl'][0]}, {p['pair_wtl'][1]} and {p['pair_wtl'][2]} opening pairs. The six supplementary games from the initial position produced a value-only W/D/L record of {initial['wins']}/{initial['draws']}/{initial['losses']}. The primary estimate uses the 240 distinct ten-ply openings and weights the three seed pairs equally. The interval uses 50,000 draws of whole opening pairs within each seed. It describes uncertainty over openings for these six frozen networks. [Registered design](../../experiments/wide-objective-match642.md) · [Opening suite, binary and export hashes](config.json)

## Search and playing costs

Both players used the same frozen 1,024-channel native binary, lishogi rules, one search thread, QDepth 2, Advance 2, a 2,000-node root guard, PVS off and FastQLeaf off. Each move was allocated 250 ms with 40 ms of scheduling grace. A referee terminal result took precedence over fourfold repetition and the 1,000-ply cap. An engine resignation or a clock forfeit counted as a loss. Games ran on the Ryzen 9 9955HX with one game per physical core, at most 12 concurrent games and no GPU. Both players used the same default 131,072-entry transposition table and OS memory allocation.{memory} Scored play including the supplementary games spanned {result['elapsed_seconds']/60:.1f} minutes from the first dispatch to the final game receipt. Across the primary matches, timed decisions consumed {hours:.2f} core-hours. The timing measurements cover completed replies.

| Primary diagnostic | Value only | Value + ranking |
|---|---:|---:|
| Median completed depth | {a['median_depth']} | {b['median_depth']} |
| Median reported nodes per decision | {a['median_nodes']:,.0f} | {b['median_nodes']:,.0f} |
| Median elapsed ms | {a['median_ms']:.1f} | {b['median_ms']:.1f} |
| Time forfeits | {a['time_losses']} | {b['time_losses']} |

The offline ablation found that value-only training improved teacher-value accuracy while the joint arm more often agreed on sibling ordering. This match measures the effect of their exported evaluations inside this specific search at this clock. The earlier fit costs, teacher conditions and validation measurements are available separately. [Training experiment](../wide-objective642/REPORT.md)

## Reproduction

From the chushogi repository root on this host, the following command freezes the runtime and game plan, resumes any incomplete pairs, validates the configuration of every game, replays both samples and writes the result. Completed receipts are retained. To obtain an independent elapsed-time replication, use a separate run directory or checkout and record the new hardware load and timings.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /tmp/chu-research-env/bin/python -u research/experiments/wide_objective_match642.py
/tmp/chu-research-env/bin/python research/experiments/wide_objective_match642.py --status
```
"""
    (OUT/'REPORT.md').write_text(text)


def main():
    cfg=read(OUT/'config.json')
    samples,dispatches=collect(cfg)
    primary=quantify(samples['primary'],cfg)
    initial=tally(samples['initial'])
    initial['by_seed']={str(s):tally([g for g in samples['initial'] if g['fit_seed']==s]) for s in study.SEEDS}
    trials={'primary':primary,'initial':initial}
    tmp=OUT/'pending.gz'
    with tmp.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as stream:
        data={k:dict(config=dict(pairs=trials[k]['pairs'],protocol=sha(OUT/'config.json'),side_a='value'),
                     games=v,summary=trials[k]) for k,v in samples.items()}
        stream.write(json.dumps(data,separators=(',',':')).encode())
    subprocess.run([sys.executable,'tests/ab_replay.py',str(tmp)],cwd=SNAP,check=True)
    archive=OUT/'games.json.gz'
    tmp.replace(archive)
    result=dict(protocol=sha(OUT/'config.json'),report_driver=sha(__file__),archive=sha(archive),**trials,
                play=diagnostics(samples['primary']),pairs_by_core=dict(Counter(d['core'] for d in dispatches)),
                foreign_cpu_at_launch_median=statistics.median(d['foreign_busy_cpus'] for d in dispatches),
                all_games=sum(len(g) for g in samples.values()))
    last_game=max(p.stat().st_mtime for p in RUN.glob('pairs/*/game-*.json'))
    result['elapsed_seconds']=last_game-min(d['unix'] for d in dispatches)
    sample=RUN/'sampled-memory.json'
    if sample.exists():
        m=read(sample)
        result['sampled_engine_memory']=dict(processes=m['processes'],unix=m['unix'],measurement=m['sample'],
            median_mib=statistics.median(m['KiB'])/1024,range_mib=[min(m['KiB'])/1024,max(m['KiB'])/1024])
    save(OUT/'summary.json',result)
    write_report(result)
    print('Primary',primary['wins'],primary['draws'],primary['losses'],primary['score'],primary['paired95'],flush=True)


if __name__=='__main__':
    main()
