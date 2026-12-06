"""Replay every selected defense with the command-line referee and verify the geometry."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import lion_encounters642 as exp
from common import save, sha


def check_fixtures():
    # Capturing the lion with the last king fails if an enemy prince can then take it.
    safe = 'p10k/12/12/12/12/5n6/6K5/12/12/12/12/P11 b - 1'
    lost = safe.replace('12/5n6','4+e7/5n6')
    igui = 'k10p/12/12/12/5N6/5n6/7K4/12/12/12/12/11P b - 1'
    results = exp.run_scanner('defenses',[s+'\t7f' for s in [safe,lost,igui]])
    a,b,c = [set(v.split()) for v in results]
    assert 'capture:6g7f' in a and 'capture:6g7f' not in b
    assert {'capture:7e7f7e','escape:5g4g'} <= c


def main():
    check_fixtures()
    plan = exp.task.read_archive(exp.OUT/'plan.json.gz')
    total = Counter()
    with closing(exp.pilot.Player(str(exp.ROOT/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        for r in plan:
            prefix = r['moves'][:r['ply']]
            ref.cmd('position sfen '+exp.pilot.INITIAL+' moves '+' '.join(prefix),'ok')
            assert ref.cmd('sfen','sfen')==r['before']
            ref.cmd('move '+r['approach'],'ok')
            assert ref.cmd('sfen','sfen')==r['after']
            board = exp.board(r['after'])
            origin,*_,lion = exp.SQUARE.findall(r['approach'])
            assert board[lion].lower() in ('n','+o')
            royals = [s for s,p in board.items() if p.lower() in ('k','+e') and p.isupper()!=board[lion].isupper()]
            assert len(royals)==r['royals'] and r['from_distance']>r['to_distance']
            assert [min(exp.distance(s,t) for t in royals) for s in [origin,lion]]==[r['from_distance'],r['to_distance']]
            legal = set(ref.cmd('legal','legal').split())
            for move,action in r['defenses'].items():
                assert move in legal
                child,status = exp.pilot.after(ref,r['after'],move)
                assert status=='playing'
                pieces = exp.board(child)
                if action=='capture':
                    assert pieces.get(lion)!=board[lion]
                else:
                    start,*_,end = exp.SQUARE.findall(move)
                    assert start in royals and exp.distance(start,lion)<=2 and pieces[end]==board[start]
                    assert all(exp.distance(end,s)>2 for s,p in pieces.items() if
                               p.lower() in ('n','+o') and p.isupper()==board[lion].isupper())
                attacker = 'sente' if child.split()[1]=='b' else 'gote'
                replies = ref.cmd('legal','legal').split()
                for reply in replies:
                    _,outcome = exp.pilot.after(ref,child,reply)
                    assert outcome.split()[-1]!=attacker, (r['id'],move,reply)
                total[action]+=1
            assert r['defenses'] and len({c['sfen'] for c in r['children']})==3
            for c in r['children']:
                assert exp.pilot.after(ref,r['sfen'],c['move'])[0]==c['sfen']
    report = dict(roots=len(plan),witnesses=dict(total),plan=sha(exp.OUT/'plan.json.gz'),
                  referee=sha(exp.ROOT/'chushogi-gen'),driver=sha(__file__))
    save(exp.OUT/'defense-audit.json',report)
    print(report)


if __name__=='__main__':
    main()
