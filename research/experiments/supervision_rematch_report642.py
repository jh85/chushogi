"""Independently audit and report the fixed-sample signed-16 confirmation."""
from collections import Counter
from contextlib import closing
import fcntl
import gzip
import json
import statistics
import numpy as np

import supervision_rematch642 as rematch
from common import save, sha


def report():
    cfg=rematch.prev.load(rematch.OUT/'config.json')
    result=rematch.prev.load(rematch.OUT/'match-summary.json')
    archive=rematch.OUT/'match-games.json.gz'
    assert sha(archive)==result['archive'] and sha(rematch.OUT/'config.json')==result['protocol']
    assert result['candidate']==sha(rematch.A) and result['incumbent']==sha(rematch.B)
    with gzip.open(archive,'rt') as stream:
        match=json.load(stream)['250']
    flat,clusters=[],[]
    cores=Counter()
    reasons=Counter()
    external=[]
    with closing(rematch.prev.Player(str(rematch.SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        for n,row in enumerate(cfg['paired_suite']):
            moves,_=rematch.prev.opening(ref,10,row['seed'])
            assert moves==row['moves'] and ref.cmd('sfen','sfen')==row['sfen']
            games=match['games'][2*n:2*n+2]
            assert len(games)==2 and [g['side_a'] for g in games]==[0,1]
            assert all(g['pair']==n and g['moves'][:10]==moves for g in games)
            scores=[g['score'] for g in games]
            dispatch=rematch.prev.load(rematch.folder(n)/'dispatch.json')
            assert all(g['cpu']==dispatch['core'] for g in games)
            cores[dispatch['core']]+=1
            external.append(dispatch['foreign_busy_cpus'])
            reasons.update(g['reason'] for g in games)
            flat.extend(scores)
            clusters.append(statistics.mean(scores))
    assert len(flat)==1940 and len(clusters)==970 and all(s in (0,.5,1) for s in flat)
    w,d,l=flat.count(1),flat.count(.5),flat.count(0)
    assert (w,d,l)==(result['wins'],result['draws'],result['losses'])
    a=np.asarray(clusters)
    rng=np.random.default_rng(cfg['bootstrap'])
    draws=[a[rng.integers(970,size=(250,970))].mean(axis=1) for _ in range(200)]
    low,high=np.quantile(np.concatenate(draws),[.025,.975])
    assert [low,high]==result['paired95'] and statistics.mean(flat)==result['score']
    assert dict(reasons)==result['reasons']
    audit=dict(protocol=sha(rematch.OUT/'config.json'),archive=sha(archive),source=sha(__file__),
        pairs=len(clusters),games=len(flat),wins=w,draws=d,losses=l,score=statistics.mean(clusters),
        paired95=[float(low),float(high)],pairs_by_core=dict(cores),
        foreign_busy_cpus_at_launch=dict(median=statistics.median(external),minimum=min(external),maximum=max(external)))
    save(rematch.OUT/'audit.json',audit)
    if low>.5:
        decision='The independent result supports the deep-label candidate as the stronger of these two exports at this clock.'
    elif high<.5:
        decision='The independent result supports the incumbent as the stronger of these two exports at this clock.'
    else:
        decision='The paired interval includes an even score. Retain the incumbent as the reference because this confirmation leaves the strength difference unresolved.'
    cp,ip=result['candidate_play'],result['incumbent_play']
    content=f"""# Independent confirmation of the deep-label signed-16 evaluator

The deep-label candidate scored **{result['score']:.2%}** against the frozen incumbent at 250 ms per move, with **{w} wins, {d} draws and {l} losses**. The 95% opening-paired bootstrap interval was **{low:.2%}–{high:.2%}**. {decision} [Verified summary](match-summary.json) · [Independent tally](audit.json)

All 970 prespecified openings were played from both sides and all 1,940 games passed referee replay. The candidate won, split and lost {result['pair_wtl'][0]}, {result['pair_wtl'][1]} and {result['pair_wtl'][2]} opening pairs. It scored {result['score_by_side'][0]:.2%} as sente and {result['score_by_side'][1]:.2%} as gote. The previous 96-pair pilot scored 53.125%. The primary result above uses only fresh openings. [Protocol](../../experiments/supervision-rematch642.md) · [Opening suite and frozen hashes](config.json) · [Game archive](match-games.json.gz)

Each player used the same alpha-beta binary, lishogi rules, a 2,000-node root guard and QDepth 2. Each game used one physical Ryzen 9 9955HX core with one search thread and a 40 ms scheduling grace. No GPU was used. Time forfeits for the candidate and incumbent were {cp['time_losses']} and {ip['time_losses']}. The scheduler varied the number of simultaneous pairs with available CPU capacity. At pair launch, median estimated external CPU activity was {statistics.median(external):.1f} busy cores. Those estimates measure host activity at dispatch and do not guarantee exclusive core use throughout a game.

| Timed diagnostic | Candidate | Incumbent |
|---|---:|---:|
| Median nodes per move | {cp['median_nodes']:,} | {ip['median_nodes']:,} |
| Median completed depth | {cp['median_depth']} | {ip['median_depth']} |
| Summed decision hours | {cp['decision_hours']:.2f} | {ip['decision_hours']:.2f} |

The two exports have identical NNUE architecture. This confirmation tests their frozen weights and training histories against one another. The prior guarded NNUE versus AlphaZero 642 match remains the direct cross-engine comparison. [Architecture review](ARCHITECTURE.md) · [Earlier AlphaZero results](../../experiments/guard-vs-az642.md#results)
"""
    path=rematch.OUT/'REPORT.md'
    temp=path.with_suffix('.tmp')
    temp.write_text(content)
    temp.replace(path)
    print(content.splitlines()[2],flush=True)


if __name__=='__main__':
    with (rematch.RUN/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        report()
