"""Audit paired assignments, preferences, and the selected targets from the game archives."""
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'research/experiments'))
import strong_continuations642 as exp
from common import save,sha

OUT=exp.OUT


def result(game,ref):
    """Read the winner directly from the referee or the side resigning."""
    moves=game['moves']
    ref.cmd('position sfen '+exp.prev.INITIAL+' moves '+' '.join(moves),'ok')
    state=ref.cmd('status','status').split()
    reason=game['reason']
    if reason=='resign':
        assert state==['playing']
        return 1-len(moves)%2
    if reason in ('repetition','moveLimit'):
        assert state==['playing']
        if reason=='moveLimit': assert len(moves)==1000
        return None
    assert state[0]==reason
    return {'sente':0,'gote':1}.get(state[-1])


def verdict(gaps):
    signs=tuple(np.sign(gaps))
    if signs==(1,1): return 'az'
    if signs==(-1,-1): return 'nnue'
    if signs==(0,0): return 'both_tie'
    if 0 in signs: return 'one_tie'
    return 'conflict'


def verify_games():
    cfg=exp.prev.load(OUT/'config.json')
    summary=exp.prev.load(OUT/'decision.json')
    assert sha(OUT/'config.json')==summary['protocol']
    assert sha(OUT/'games.json.gz')==summary['archive']
    assert sha(OUT/'positions.json.gz')==summary['positions']
    original=exp.prev.load(exp.prev.OUT/'config.json')
    gamespec={s['id']:s for s in original['suites']['source']}
    histories={g['pair']:g['moves'] for g in exp.read_archive(exp.prev.OUT/'sources.json.gz')}
    rows=exp.read_archive(OUT/'positions.json.gz')
    assert sorted(r['id'] for r in rows)==sorted(cfg['keys']) and len(rows)==48
    growth=defaultdict(list)
    transitions=Counter()
    groups={}
    for name,path,budget in [('old',exp.prev.OUT/'continuations.json.gz',[60000,8]),('strong',OUT/'games.json.gz',[240000,32])]:
        games={}
        for g in exp.read_archive(path):
            spec=gamespec[g['pair']]
            if spec['split']=='holdout':
                assert name=='old'
                continue
            key=(spec['seed'],g['window'],g['child'],g['side_a'])
            assert key not in games and g['work']==budget and g['seed']==100*key[0]+10*key[1]+key[3]
            assert spec['split']=='train'
            games[key]=g
        assert len(games)==192
        groups[name]=games
    with closing(exp.prev.Player(str(exp.prev.SNAP/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        for r in rows:
            root=r['moves']
            spec=next(s for s in gamespec.values() if s['seed']==r['seed'])
            assert r['ply']==len(root) and root==histories[spec['id']][:len(root)]
            assert r['children'][int(len(root)%2!=spec['side_ab'])]['move']==histories[spec['id']][len(root)]
            for name,games in groups.items():
                gaps=np.zeros(2)
                for side in (0,1):
                    for c in (0,1):
                        game=games.pop((r['seed'],r['window'],c,side))
                        assert game['opening']==len(root)+1 and game['moves'][:game['opening']]==root+[r['children'][c]['move']]
                        win=result(game,ref)
                        score=.5 if win is None else float(win==len(root)%2)
                        assert (.5 if win is None else float(win==side))==game['score']
                        assert score==r['children'][c][name][side]
                        gaps[side]+=score*(2*c-1)
                assert verdict(gaps)==r[name]
            transitions[r['old'],r['strong']]+=1
            growth[r['seed']].append(int(r['strong'] in ('nnue','az'))-int(r['old'] in ('nnue','az')))
    assert all(not g for g in groups.values())
    assert all(v==transitions[a,b] for a,sub in summary['transition'].items() for b,v in sub.items())
    assert len(growth)==24 and all(len(v)==2 for v in growth.values())
    rates=np.array([np.mean(growth[k]) for k in sorted(growth)])
    rng=np.random.default_rng(cfg['bootstrap_seed'])
    boot=rates[rng.integers(24,size=(50000,24))].mean(axis=1)
    np.testing.assert_allclose(np.quantile(boot,[.025,.975]),summary['paired95'])
    assert rates.mean()==summary['changed_yield']
    totals=Counter(r['strong'] for r in rows)
    old_strict=[r for r in rows if r['old'] in ('az','nnue')]
    assert len(old_strict)==6 and summary['strict']==totals['az']+totals['nnue']
    assert sum(r['strong']==r['old'] for r in old_strict)==summary['retained']
    assert summary['selected']==('rollouts' if summary['strict']>=25 and summary['retained']>=4 else 'search')
    return rows,summary


def verify_data(rows):
    from research.train import features
    report=exp.prev.load(OUT/'data-selection.json')
    ds=exp.read_archive(OUT/'training-data.json.gz')
    assert sha(OUT/'training-data.json.gz')==report['training'] and sha(OUT/'training-tensors.npz')==report['tensors']
    assert report['decision']==sha(OUT/'decision.json') and report['protocol']==sha(OUT/'search/config.json')
    count=0
    value=0
    by_id={r['id']:r for r in rows}
    ranked=[]
    with np.load(OUT/'training-tensors.npz') as arrays:
        assert list(arrays['root_ids'])==[r['id'] for r in ds]==[r['id'] for r in rows]
        ids,targets,mask=(arrays[k] for k in ('ids','targets','mask'))
        assert not mask[:,2].any() and not ids[:,2].any() and not targets[:,2].any()
        for i,r in enumerate(ds):
            assert r['split']=='train' and r['moves']==rows[i]['moves'] and r['sfen']==rows[i]['sfen']
            for j,c in enumerate(r['children']):
                assert c['move']==rows[i]['children'][j]['move'] and c['sfen']==rows[i]['children'][j]['sfen']
                loc=features(c['sfen'])
                assert ids[i,j,:len(loc)].tolist()==loc and not ids[i,j,len(loc):].any()
                ordinary=True
                for budget in (256,1024):
                    l=c['labels'][str(budget)]
                    if l['source']=='search':
                        assert l['search']['visits']==budget and 1-l['search']['root_score']==l['points']
                    else:
                        ordinary=False
                assert bool(mask[i,j])==ordinary==c['use_value']
                assert c['value_target']==(c['labels']['1024']['points'] if ordinary else None)
                if ordinary:
                    value+=1
                    assert np.isclose(targets[i,j,1],c['value_target'])
                else: assert not targets[i,j].any()
            delta=[r['children'][1]['labels'][str(b)]['points']-r['children'][0]['labels'][str(b)]['points'] for b in (256,1024)]
            wanted=None
            if mask[i,:2].all():
                ranked.append((-abs(delta[1]),r['seed'],r['window'],r['id'],delta))
                if np.sign(delta[0])==np.sign(delta[1]) and min(map(abs,delta))>=.01: wanted=int(delta[1]>0)
            assert r['rank_preferred_child']==wanted
            if wanted is not None:
                count+=1
                assert int(np.argmax(targets[i,:2,0]))==wanted==int(np.argmax(targets[i,:2,1]))
            else: assert targets[i,0,0]==targets[i,1,0]
        # Score the actual sparse training IDs with the archived signed-16
        # weights, then check mover perspective against a fresh C++ process.
        network=exp.prev.SNAP/'prior-signed.nnue'
        payload=network.read_bytes()
        assert payload[:8]==b'CHUNN001'
        weights=np.frombuffer(payload[8:],dtype='<i2').reshape(-1,16).astype(np.int64)
        commands=['setoption name EvalFile value '+str(network)]
        expected=[]
        for i,r in enumerate(ds):
            for j,c in enumerate(r['children']):
                x=ids[i,j]
                acc=(weights[np.abs(x)-1]*np.sign(x)[:,None]).sum(axis=0)
                acc[0]=acc[0].clip(-32768,32768)
                acc[1:]=acc[1:].clip(-256,256)
                expected.append(-int(np.clip(np.trunc(100*(acc@weights[-1])/32768),-24000,24000)))
                commands.extend(['position sfen '+c['sfen'],'eval'])
        output=subprocess.run([exp.prev.SNAP/'chushogi-ab'],input='\n'.join(commands+['quit','']),
                              capture_output=True,text=True,check=True)
        assert [-int(s.split()[1]) for s in output.stdout.splitlines() if s.startswith('eval ')]==expected
    assert value==report['ordinary_value_targets'] and count==report['ranking_pairs']
    audit=report['largest_gap_audit']
    assert [e[3] for e in sorted(ranked)[:6]]==[a['id'] for a in audit]
    for a in audit:
        r=by_id[a['id']]
        assert a['assignment_score_gaps']==[y-x for x,y in zip(r['children'][0]['strong'],r['children'][1]['strong'])]
    return report


def write_report(rows,s,d):
    old=[r for r in rows if r['old'] in ('nnue','az')]
    rest=[r for r in rows if r not in old]
    names={'nnue':'NNUE move','az':'AlphaZero move','conflict':'opposite preferences','one_tie':'one assignment tied','both_tie':'both assignments tied'}
    low,high=s['paired95']
    lines=['# Stronger continuations on the 48 training disagreements','',
        f"All 192 games passed referee replay. Both assignments strictly favored the same move on **{s['strict']}/48** positions at 240,000 alpha-beta nodes and 32 MCTS simulations, compared with **6/48** at 60,000 and eight. Strict-preference yield changed by {s['changed_yield']*100:+.2f} percentage points (descriptive 95% interval {low*100:+.2f} to {high*100:+.2f}, resampling 24 whole source games). Each label has two assignment outcomes per candidate. [Frozen design](../../experiments/strong-continuations642.md) · [All games](games.json.gz) · [Paired position results](positions.json.gz)",'',
        '| Earlier group | Strongly favors NNUE | Strongly favors AlphaZero | Opposite preferences | One assignment tied | Both assignments tied |',
        '|---|---:|---:|---:|---:|---:|']
    for name,subset in [('Strict (6)',old),('Other (42)',rest),('All (48)',rows)]:
        ct=Counter(r['strong'] for r in subset)
        lines.append('| '+' | '.join([name,*[str(ct[k]) for k in names]])+' |')
    lines+=['',f"Of the six original strict directions, {s['retained']} survived and {s['reversed']} reversed strictly. Among the other 42 positions, {s['newly_strict']} became strict. The table below identifies the original six by game seed and ply. [Decision and transition matrix](decision.json)",'',
        '| Game seed | Ply | NNUE move | AlphaZero move | Earlier preference | Stronger continuations |','|---:|---:|---|---|---|---|']
    for r in old:
        lines.append('| '+' | '.join([str(r['seed']),str(r['ply']),*[c['move'] for c in r['children']],names[r['old']],names[r['strong']]])+' |')
    if d:
        audit=d['largest_gap_audit']
        lines+=['','## Training-data choice','',
            f"The frozen rule required at least 25 strict positions and at least four retained directions. We selected full-history AlphaZero 642 search scores. Both candidate moves on each of the 48 training roots were assessed at 256 and 1,024 simulations where ordinary search applied. The file provides **{d['ordinary_value_targets']} ordinary value targets out of 96 children** and **{d['ranking_pairs']} eligible sibling rankings out of 48 pairs**. A rank requires the same direction and a gap of at least one expected-score percentage point at both budgets. A missing or tiny rank still permits ordinary value supervision. Proofs and exact outcomes carry explicit source fields. [Training histories and scores](training-data.json.gz) · [Signed-16 training tensors](training-tensors.npz) · [Selection and audit](data-selection.json)",'',
            'The following are the six largest ordinary deep-search gaps. All signed differences favor the AlphaZero nomination when positive. The search column uses percentage points. The two terminal differences use game points from the original mover when NNUE controls sente and gote, respectively.','',
            '| Root | 1,024-simulation gap (pp) | NNUE plays sente | NNUE plays gote | Included for ranking |','|---|---:|---:|---:|---|']
        for a in audit:
            gaps=a['assignment_score_gaps']
            lines.append(f"| {a['id']} | {a['search_gaps'][1]*100:+.2f} | {gaps[0]:+.1f} | {gaps[1]:+.1f} | {'yes' if a['rank_eligible'] else 'no'} |")
        ct=Counter(a['verdict'] for a in audit)
        lines+=['',f"Among these {len(audit)} comparisons both continuations strictly supported the search preference in {ct['both_agree']} and both strictly opposed it in {ct['both_disagree']}. The other {len(audit)-ct['both_agree']-ct['both_disagree']} lacked a common strict direction. Each row comes from the original training split. These are teacher-estimated targets, and playing strength still requires a separate test on fresh games.",
                '','The tensor archive provides signed one-based feature IDs, a Boolean value mask, two probability columns, and root IDs matching the JSON archive. The first two child slots represent the NNUE and AlphaZero nominations in that order. The third is padding. The second probability column gives the original mover’s 1,024-simulation value on active children. The first supplies the 256-simulation confidence input to the existing sibling-ranking loss. Both first-column entries are zero when a ranking is ineligible. Use the value mask to ignore padding and excluded children.']
    lines+=['','The stronger continuations covered '+f"{s['decisions']:,} played decisions and took {s['summed_worker_hours']:.2f} summed single-core worker hours. "+(f"Teacher labeling took {d['summed_worker_hours']:.2f} summed worker hours. " if d else '')+'The hardware was a Ryzen 9 9955HX with twelve CPU-only lanes and one inference thread per lane. [Configuration and hashes](config.json) · [Independent audit](audit.json)','',
        '## Reproduce','',
        'From the chushogi checkout, run the following commands. Each completed game and searched position is resumable.','',
        '```sh','export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1','py=/tmp/chu-research-env/bin/python',
        'nice -n 10 taskset -c 4-15 "$py" research/experiments/strong_continuations642.py',
        *(['nice -n 10 taskset -c 4-15 "$py" research/experiments/strong_continuations_data642.py'] if d else []),
        'nice -n 10 taskset -c 3 "$py" research/diagnostics/check_strong_continuations642.py','```','']
    tmp=OUT/'REPORT.tmp'
    tmp.write_text('\n'.join(lines))
    tmp.replace(OUT/'REPORT.md')


def main():
    rows,summary=verify_games()
    data=verify_data(rows) if summary['selected']=='search' else None
    save(OUT/'audit.json',dict(driver=sha(__file__),protocol=sha(OUT/'config.json'),
         old_games_checked=192,new_games_checked=192,source_games=24,roots=48,
         bootstrap=summary['paired95'],verified_decision=sha(OUT/'decision.json'),
         verified_selection=sha(OUT/'data-selection.json') if data else None,
         tensor_cpp_checks=2*len(rows) if data else 0))
    write_report(rows,summary,data)
    print('Paired histories, original-mover scores, transitions and selected data verified.')


if __name__=='__main__':
    main()
