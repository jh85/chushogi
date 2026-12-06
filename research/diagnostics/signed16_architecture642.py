"""Inspect the frozen signed-16 exports and coverage of simple layer-stack selectors."""
from collections import Counter, defaultdict
from contextlib import closing, ExitStack
import os
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/experiments'))
import supervision_transfer642 as study
from common import save, sha
from move_ranking import ab_player, static
from sibling_scale642 import ordinary
from train import FEATURES

OUT = ROOT/'research/results/supervision-rematch642'
MODELS = {'deep_label':study.OUT/'models/search-1234200.nnue','incumbent':study.prev.SNAP/'prior-signed.nnue'}


def network(path):
    data=path.read_bytes()
    assert data[:8]==b'CHUNN001' and len(data)==8+2*16*(FEATURES+1)
    head=struct.unpack('<16h',data[-32:])
    return dict(sha256=sha(path),header=data[:8].decode(),input_rows=FEATURES,width=16,
                bytes=len(data),int16_parameters=(len(data)-8)//2,nonzero_residual_outputs=sum(w!=0 for w in head[1:]),
                residual_bound_cp=100*sum(map(abs,head[1:]))/128)


def coverage():
    occupied=Counter()
    material_games=defaultdict(set)
    royals=Counter()
    ranks=Counter()
    rank_games=defaultdict(set)
    total=0
    for path in (study.BROAD,study.EARLIER,study.DEEP):
        for r in study.study.read_archive(path):
            if r['split']!='train':
                continue
            for c in r['children']:
                if not (c['use_value'] if path==study.DEEP else ordinary(c)):
                    continue
                board,turn,_,_=c['sfen'].split()
                royal=[[],[]]
                count=0
                for y,rank in enumerate(board.split('/')):
                    for token in re.findall(r'\+?[a-zA-Z]',rank):
                        count+=1
                        if token.lower() in ('k','+e'):
                            side=int(token[-1].islower())
                            royal[side].append(y if side else 11-y)
                phase='up_to_48' if count<=48 else 'over_48'
                occupied[phase]+=1
                material_games[phase].add(r['seed'])
                royal_count=','.join(map(str,map(len,royal)))
                royals[royal_count]+=1
                if all(len(rr)==1 for rr in royal):
                    who=int(turn=='w')
                    key=f'{royal[who][0]//4},{royal[1-who][0]//4}'
                else:
                    key='fallback'
                ranks[key]+=1
                rank_games[key].add(r['seed'])
                total+=1
    return dict(ordinary_children=total,piece_count=dict(occupied),
        games_by_piece_count={k:len(v) for k,v in material_games.items()},royals_sente_gote=dict(royals),
        own_enemy_royal_rank_groups=dict(ranks),games_by_royal_rank_group={k:len(v) for k,v in rank_games.items()},
        corpora={str(p.relative_to(ROOT)):sha(p) for p in (study.BROAD,study.EARLIER,study.DEEP)})


def symmetric_opening():
    os.chdir(study.prev.SNAP)
    with closing(study.prev.Player('./chushogi-gen','')) as ref, ExitStack() as stack:
        ref.cmd('rules lishogi','ok')
        ref.cmd('position sfen '+study.prev.INITIAL,'ok')
        before=ref.cmd('sfen','sfen')
        moves=['1i1h','1d1e']
        for m in moves:
            assert m in ref.cmd('legal','legal').split()
            ref.cmd('move '+m,'ok')
            assert ref.cmd('status','status')=='playing'
        after=ref.cmd('sfen','sfen')
        assert before.split()[0]!=after.split()[0] and study.sibling.input_key(before)==study.sibling.input_key(after)
        scores={}
        for name,path in MODELS.items():
            engine=ab_player(stack,str(path))
            scores[name]=[static(engine,s) for s in (before,after)]
            assert scores[name][0]==scores[name][1]
        return dict(moves=moves,before=before,after=after,effective_input_sha=study.sibling.input_key(before).hex(),scores_cp=scores)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/'architecture-audit.json',dict(models={k:network(p) for k,p in MODELS.items()},
        coverage=coverage(),opening=symmetric_opening()))
