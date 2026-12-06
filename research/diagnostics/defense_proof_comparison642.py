"""Compare the deeper choices to independently solved defense pairs and replay one proof."""
from contextlib import closing
from pathlib import Path
import subprocess
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import surviving_defenses642 as exp
from common import sha,save


def winner_for_each_reply(ref,row,child,attack):
    root,history,_=exp.replay(ref,row['moves'])
    attacker='gote' if root.split()[1]=='b' else 'sente'
    def after(sfen,move,seen):
        position,status=exp.pilot.after(ref,sfen,move)
        updated=seen.copy()
        key=exp.pilot.board_key(position)
        updated[key]+=1
        return position,updated,exp.pilot.terminal(status,attacker,updated[key],int(position.split()[3])-1)
    first,seen,end=after(root,child['move'],history)
    assert first==child['sfen'] and end is None
    second,seen,end=after(first,attack,seen)
    assert end is None  # Both defenses already passed the one-reply test.
    defenses=sorted(ref.cmd('legal','legal').split())
    branches={}
    for reply in defenses:
        third,counts,end=after(second,reply,seen)
        if end==1:
            branches[reply]=None
            continue
        assert end is None
        continuations=sorted(ref.cmd('legal','legal').split())
        for final in continuations:
            if after(third,final,counts)[2]==1:
                branches[reply]=final
                break
        assert reply in branches, (row['seed'],reply)
    return branches


def five_ply_check(row,defense):
    # Test the teacher's proposed attack on the longer-surviving alternative. Every legal defense must lose.
    candidate=defense['labels']['1024']['search']['best_move']
    history_moves=[*row['moves'],defense['move'],candidate]
    budget=500000
    with closing(exp.pilot.Player(str(exp.ROOT/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        p,history,_=exp.replay(ref,history_moves)
        attacker='gote' if p.split()[1]=='b' else 'sente'
        replies=sorted(ref.cmd('legal','legal').split())
        branches,inputs,live={},{},[]
        for m in replies:
            child,status=exp.pilot.after(ref,p,m)
            k=exp.pilot.board_key(child)
            points=exp.pilot.terminal(status,attacker,history[k]+1,len(history_moves)+1)
            if points is not None:
                branches[m]='win' if points==1 else 'no-within-depth'
            else:
                inputs[m]=child+'\t'+' '.join(history_moves+[m])
                live.append(m)
    if live:
        run=subprocess.run([exp.RUN/'defense-proof','3',str(budget)],input='\n'.join(inputs[m] for m in live)+'\n',
                           text=True,capture_output=True,check=True)
        for m,line in zip(live,run.stdout.splitlines(),strict=True): branches[m]=line.split('\t')[0]
    return dict(root_defense=defense['move'],proposed_attack=candidate,per_reply_three_ply_budget=budget,
                forced_within_five=bool(branches) and all(v=='win' for v in branches.values()),branches=branches)


def run():
    directory=exp.OUT/'proof'
    proof=exp.task.read_archive(directory/'positions.json.gz')
    assert sha(directory/'positions.json.gz')==exp.pilot.load(directory/'summary.json')['archive']
    plan=exp.task.read_archive(exp.OUT/'plan.json.gz')
    held=[r for r in plan if r['split']=='test']
    clear=[]
    for i,(row,p) in enumerate(zip(held,proof,strict=True)):
        assert row['seed']==p['seed'] and [c['move'] for c in row['children']]==[c['defense'] for c in p['children']]
        verdict=[c['verdict'] for c in p['children']]
        if set(verdict)=={'win','no-within-depth'}:
            clear.append((i,verdict.index('no-within-depth')))
    assert clear
    idx,better=min(clear,key=lambda item:held[item[0]]['seed'])
    r=held[idx]
    bad=r['children'][1-better]
    attack=proof[idx]['children'][1-better]['winning_attack']
    with closing(exp.pilot.Player(str(exp.ROOT/'chushogi-gen'),'')) as ref:
        ref.cmd('rules lishogi','ok')
        branches=winner_for_each_reply(ref,r,bad,attack)
    example=dict(game=r['seed'],ply=r['ply'],sfen=r['sfen'],approaching_move=r['approach'],
           defense_survives_three=r['children'][better]['move'],losing_defense=bad['move'],winning_attack=attack,
           defensive_replies_checked=len(branches),finishes=branches)
    save(directory/'example.json',example)
    print('Verified three-ply proof against every reply in game',r['seed'],flush=True)
    if sys.argv[1:]==['--example-only']: return
    labels=exp.task.read_archive(exp.OUT/'labels.json.gz')
    rows=[r for r in labels if r['split']=='test']
    raw=exp.task.read_archive(exp.OUT/'predictions.json.gz')
    assert raw['game_ids']==[r['seed'] for r in rows]==[r['seed'] for r in held]
    longer=five_ply_check(rows[idx],rows[idx]['children'][better])
    save(directory/'longer-line.json',longer)
    def correct(values,good):
        return (1+np.sign(values[good]-values[1-good]))/2
    teachers={}
    for n in ['64','256','1024']:
        teachers[n]=sum(correct([c['labels'][n]['points'] for c in rows[i]['children']],good) for i,good in clear)
    models={}
    for metric in ['static','depth2','depth3']:
        models[metric]={}
        for name,values in raw[metric].items():
            models[metric][name]=sum(correct(values[i],good) for i,good in clear)
    save(directory/'comparison.json',dict(games=[held[i]['seed'] for i,_ in clear],total=len(clear),
         credit='1 for avoiding the proven three-ply loss, half for tied scores',
         teacher_credit=teachers,nnue_credit=models,example_sha256=sha(directory/'example.json'),
         labels_sha256=sha(exp.OUT/'labels.json.gz'),predictions_sha256=sha(exp.OUT/'predictions.json.gz'),
         driver=sha(__file__)))
    print('Compared teachers and all available learner scores on',len(clear),'decisive pairs.')


if __name__=='__main__':
    run()
