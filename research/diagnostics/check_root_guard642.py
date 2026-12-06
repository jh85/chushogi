"""Audit the guard against earlier full-history proofs and the frozen unguarded engine."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import root_guard642 as match
from common import save,sha
from match import USI

pilot, task = match.study.pilot, match.study.task


def tactics():
    old=match.study.old
    proof=old.OUT/'proof/positions.json.gz'
    if sha(proof)!=pilot.load(old.OUT/'proof/summary.json')['archive']: raise ValueError('changed tactical reference')
    plan={r['seed']:r for r in task.read_archive(old.OUT/'plan.json.gz')}
    cases=[(plan[r['seed']],c) for r in task.read_archive(proof) for c in r['children']]
    batch=''.join('position startpos moves '+' '.join([*r['moves'],c['defense']])+'\n' for r,c in cases)
    output={}
    for budget in [match.BUDGET,1000000]:
        lines=subprocess.run(['./ab-lab','guard3',str(budget)],input=batch,text=True,capture_output=True,
                             check=True).stdout.splitlines()
        counts=Counter()
        for (_,c),line in zip(cases,lines,strict=True):
            verdict,nodes=line.split()
            assert 0<int(nodes)<=budget
            if c['verdict']!='unknown' and verdict!='unknown': assert c['verdict']==verdict
            counts[c['verdict']+' -> '+verdict]+=1
        output[str(budget)]=dict(counts)
    model=str(match.SNAP/match.MODEL)
    roots=pilot.load(match.ROOT/'research/results/sibling-pilot642/width-cost.json')['roots']
    binaries=[match.ROOT/'research/runs/lion-royal642/build/chushogi-ab',match.SNAP/'chushogi-ab']
    expected=pilot.load(match.study.OUT/'match/config.json')['files']['chushogi-ab']
    if sha(binaries[0])!=expected: raise ValueError('wrong pre-change binary')
    baseline=None
    for path in binaries:
        values=[]
        with closing(USI(str(path))) as engine:
            engine.send('setoption name EvalFile value '+model)
            engine.send('setoption name QDepth value 2')
            engine.ready()
            for sfen in roots:
                engine.send('position sfen '+sfen)
                engine.send('go depth 3')
                score,stats=engine.read('info',time.monotonic()+30)
                move,_=engine.read('bestmove',time.monotonic()+30)
                values.append((move,score.split(' score cp ')[1],stats['nodes'],stats['qnodes'],stats['tthits']))
        if baseline is not None: assert values==baseline
        baseline=values
    save(match.OUT/'tactics.json',dict(cases=len(cases),comparison=output,archived_reference=sha(proof),
        lab=sha('ab-lab'),binary=sha(binaries[1]),previous_binary=expected,unchanged_depth3_roots=len(roots),
        depth3_nodes=sum(row[2] for row in baseline),driver=sha(__file__)))
    print('Tactical comparisons',output,'guard-off matches at depth 3',len(roots),flush=True)


def audit_games():
    old=match.study.old
    solver=old.RUN/'defense-proof'
    assert sha(solver)==pilot.load(old.OUT/'proof/config.json')['binary']
    receipt=pilot.load(match.OUT/'summary.json')
    path=match.OUT/'games.json.gz'
    assert sha(path)==receipt['archive']
    games=task.read_archive(path)['250']['games']
    # Check one rejection per game with the earlier full-width executable. Use
    # the earliest such decision and first rejected move, independent of outcome.
    lines,keys,cases=[],[],[]
    with closing(pilot.Player(str(match.SNAP/'chushogi-gen'),'')) as ref, closing(USI(str(match.SNAP/'chushogi-ab'))) as control:
        control.send('setoption name EvalFile value '+str(match.SNAP/match.MODEL))
        for opt in ['QDepth=2','RootGuardNodes=0',*match.OPTIONS]:
            name,value=opt.split('=')
            control.send(f'setoption name {name} value {value}')
        control.ready()
        ref.cmd('rules lishogi','ok')
        for r in games:
            for i,m in enumerate(r['trace'],r['opening']):
                if not m.get('guardmoves'): continue
                root,history,_=old.replay(ref,r['moves'][:i])
                attacker=('sente','gote')[(i+1)%2]
                case=dict(pair=r['pair'],side_a=r['side_a'],ply=i,rejected=m['guardmoves'][0],played=r['moves'][i])
                choices=['rejected','played']
                if m['depth']>0:
                    control.send('position startpos moves '+' '.join(r['moves'][:i]))
                    control.send('go depth '+str(m['depth']))
                    answer,stats=control.read('bestmove',time.monotonic()+60)
                    case.update(unguarded=answer.split()[1],depth=m['depth'])
                    choices.append('unguarded')
                for which in choices:
                    sfen,status=pilot.after(ref,root,case[which])
                    points=pilot.terminal(status,attacker,history[pilot.board_key(sfen)]+1,i+1)
                    if points is not None:
                        case[which+'_verdict']='win' if points==1 else 'no-within-depth'
                    else:
                        keys.append((case,which+'_verdict'))
                        lines.append(sfen+'\t'+' '.join([*r['moves'][:i],case[which]]))
                cases.append(case)
                break
    if lines:
        output=subprocess.run([solver,'3','1000000'],input='\n'.join(lines)+'\n',text=True,
                              capture_output=True,check=True).stdout.splitlines()
        for (case,key),line in zip(keys,output,strict=True):
            case[key]=line.split('\t')[0]
    rejected=Counter(c['rejected_verdict'] for c in cases)
    played=Counter(c['played_verdict'] for c in cases)
    control_pairs=Counter(c['unguarded_verdict']+' -> '+c['played_verdict'] for c in cases if 'unguarded' in c)
    assert not rejected['no-within-depth']
    save(match.OUT/'game-audit.json',dict(games=len(games),games_with_rejections=len(cases),
        historical_solver=sha(solver),rejected=dict(rejected),played=dict(played),
        equal_depth_unguarded_to_played=dict(control_pairs),cases=cases,archive=sha(path)))
    print('Independent game proof audit',dict(rejected),'played options',dict(played),'equal depth',dict(control_pairs),flush=True)


if __name__=='__main__':
    import os
    os.chdir(match.ROOT)
    if sys.argv[1:]==['--games']: audit_games()
    elif not sys.argv[1:]: tactics()
    else: raise ValueError('expected no arguments or --games')
