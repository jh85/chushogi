"""Independently check mover perspective, split, outcomes, and paired experiment summaries."""
from collections import Counter, defaultdict
from contextlib import closing
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/experiments'))
import disagreement_rollouts642 as exp
from common import save,sha


def read(path):
    if path.suffix=='.gz':
        with gzip.open(path,'rt') as f: return json.load(f)
    return exp.load(path)


def main():
    out=exp.OUT
    cfg=read(out/'config.json')
    labels=read(out/'labels.json.gz')
    continuations=read(out/'continuations.json.gz')
    sources=read(out/'sources.json.gz')
    verified=read(out/'offline.json')
    match=read(out/'match-summary.json')
    assert verified['labels']==sha(out/'labels.json.gz') and match['archive']==sha(out/'match-games.json.gz')
    spec=cfg['suites']['source']
    branches={}
    for g in continuations:
        key=(spec[g['pair']]['seed'],g['window'],g['child'],g['side_a'])
        assert key not in branches
        branches[key]=g
    assert len(sources)==36 and len(branches)==len(labels)*4
    costs=Counter()
    directions=defaultdict(Counter)
    with closing(exp.Player(str(exp.SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        for r in labels:
            role=r['ply']%2
            rootspec=next(s for s in spec if s['seed']==r['seed'])
            g=sources[rootspec['id']]
            assert r['split']==rootspec['split'] and g['moves'][:r['ply']]==r['moves']
            assert g['moves'][r['ply']]==r['children'][int(role!=rootspec['side_ab'])]['move']
            moves=' '.join(r['moves'])
            pos=f'position sfen {exp.INITIAL} moves {moves}'
            ref.cmd(pos,'ok')
            assert ref.cmd('sfen','sfen')==r['sfen']
            totals=[]
            for ci,c in enumerate(r['children']):
                ref.cmd(pos+' '+c['move'],'ok')
                assert ref.cmd('sfen','sfen')==c['sfen']
                points=[]
                for ab_side in (0,1):
                    game=branches.pop((r['seed'],r['window'],ci,ab_side))
                    assert game['moves'][:r['ply']+1]==r['moves']+[c['move']]
                    end=exp.INITIAL+' moves '+' '.join(game['moves'])
                    ref.cmd('position sfen '+end,'ok')
                    status=ref.cmd('status','status').split()
                    if game['reason']=='resign':
                        winner=1-len(game['moves'])%2
                    elif game['reason'] in ('repetition','moveLimit'):
                        assert status==['playing']
                        winner=None
                    else:
                        assert status[0]==game['reason']
                        winner={'sente':0,'gote':1}.get(status[-1])
                    points.append(.5 if winner is None else float(winner==role))
                    costs['continuation_decisions']+=len(game['moves'])-game['opening']+int(game['reason']=='resign')
                assert points==c['mover_points_by_ab_side'] and (sum(points)+.5)/3==c['train_target']
                totals.append(sum(points))
            directions[r['split']][int(np.sign(totals[1]-totals[0]))]+=1
    assert not branches
    for split,counts in directions.items():
        assert [counts[k] for k in [-1,0,1]]==[verified['coverage'][split][k] for k in ('nnue_better','equal','az_better')]
    by_game=defaultdict(list)
    values={(r['seed'],r['window']):np.mean([c['mover_points_by_ab_side'] for c in r['children']],axis=1)
            for r in labels if r['split']=='holdout'}
    for r in read(out/'holdout-choices.json'):
        v=values.pop((r['seed'],r['window']))
        selected=[]
        for name in ('incumbent','challenger'):
            pair=r['scores'][name]['two_plies']
            cps=np.array(pair['cp'])
            selected.append(float(v[cps==cps.max()].mean()))
            assert selected[-1]==pair['points']
        by_game[r['seed']].append(selected[1]-selected[0])
    assert not values
    delta=np.array([np.mean(v) for _,v in sorted(by_game.items())])
    effect=verified['effects']['two_plies']['incumbent']
    assert np.isclose(delta.mean(),effect['mean'])
    games=read(out/'match-games.json.gz')['250']['games']
    pair_scores=[]
    for i,opening in enumerate(cfg['suites']['match']):
        a,b=games[2*i:2*i+2]
        assert (a['pair'],b['pair'],a['side_a'],b['side_a'])==(i,i,0,1)
        assert a['moves'][:10]==b['moves'][:10]==opening['moves']
        pair_scores.append((a['score']+b['score'])/2)
    scores=Counter(g['score'] for g in games)
    assert len(games)==48 and [scores[i] for i in (1,.5,0)]==[match[k] for k in ('wins','draws','losses')]
    assert pair_scores==match['pair_scores'] and np.mean(pair_scores)==match['score']
    rng=np.random.default_rng(cfg['bootstrap'])
    means=np.array(pair_scores)[rng.integers(24,size=(50000,24))].mean(axis=1)
    np.testing.assert_allclose(np.quantile(means,[.025,.975]),match['paired95'],atol=1e-15)
    save(out/'audit.json',dict(driver=sha(__file__),protocol=sha(out/'config.json'),
        source_games=len(sources),continuations=len(continuations),perspective_checked_children=len(labels)*2,
        heldout_games=len(by_game),played_games=len(games),verified_match=sha(out/'match-games.json.gz'),
        source_decisions=sum(len(g['moves'])-g['opening']+int(g['reason']=='resign') for g in sources),**costs))
    write_report(out,verified,match,read(out/'audit.json'))


def write_report(out,off,match,audit):
    t,h=off['coverage']['train'],off['coverage']['holdout']
    d=off['effects']['two_plies']['incumbent']
    p=off['rates']['two_plies']
    low,high=match['paired95']
    verdict=('The challenger scored higher at this clock.' if low>.5 else 'The incumbent scored higher at this clock.'
             if high<.5 else 'The paired interval includes 50%. Playing strength remains unresolved in this pilot.')
    msg=f"""# Paired continuation pilot

The guarded signed-16 challenger scored **{match['score']:.1%}** against its incumbent at 250 ms per move, with {match['wins']} wins, {match['draws']} draws and {match['losses']} losses. The 95% opening-paired bootstrap interval was **{low:.1%}–{high:.1%}**. {verdict} The challenger forfeited {match['challenger_play']['time_losses']} games on time and the incumbent forfeited {match['incumbent_play']['time_losses']}. [Playing results](match-summary.json) · [All 48 games and search traces](match-games.json.gz)

The experiment generated {audit['source_games']} complete games using the frozen NNUE and AlphaZero 642. It labeled {t['positions']} disagreements from {t['games']} training games and {h['positions']} from {h['games']} held-out games. In each of {audit['continuations']} continuations the referee applied the original game history, including repetition and the ply cap. For each candidate, the two policies took turns controlling the original mover. [Source games](sources.json.gz) · [Continuation games](continuations.json.gz) · [Labels and histories](labels.json.gz)

| Split | Higher continuation score for AlphaZero's move | Same score | Higher score for NNUE's move | Opposite preferences after swapping players |
|---|---:|---:|---:|---:|
| Training | {t['az_better']} | {t['equal']} | {t['nnue_better']} | {t['opposite_preferences']} |
| Holdout | {h['az_better']} | {h['equal']} | {h['nnue_better']} | {h['opposite_preferences']} |

After two further child plies, the incumbent chose moves averaging {p['incumbent']:.1%} continuation points, the challenger {p['challenger']:.1%}, and the control with new labels masked {p['masked']:.1%}. Games are weighted equally. The challenger's change versus the incumbent was {100*d['mean']:+.2f} percentage points (descriptive game-paired 95% interval {100*d['paired95'][0]:+.2f} to {100*d['paired95'][1]:+.2f}). Each candidate has just two continuations with the frozen, reduced-budget follow-on policies. Their outcomes measure how the moves fared in this pilot. [Offline results](offline.json) · [Holdout choices](holdout-choices.json) · [Independent audit](audit.json)

The source players used 170,000 alpha-beta nodes or 16 MCTS simulations per move. Continuations used 60,000 nodes or eight simulations. Data generation covered {audit['source_decisions']:,} played decisions in source games and {audit['continuation_decisions']:,} after forced moves. The challenger fit took {read(out/'models/challenger.json')['train_seconds']:.1f} seconds on one CPU core. Timed decisions in the playing match totaled {match['challenger_play']['decision_hours']+match['incumbent_play']['decision_hours']:.2f} hours across 12 lanes. The final match used one Ryzen 9 9955HX core per game, QDepth 2 and the 2,000-node guard on both sides. [Frozen design](../../experiments/disagreement-rollouts642.md) · [Configuration and openings](config.json) · [Challenger weights](models/challenger.nnue)
"""
    temp=out/'REPORT.tmp'
    temp.write_text(msg)
    temp.replace(out/'REPORT.md')


if __name__=='__main__':
    main()
