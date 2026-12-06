"""Sample AZ time-to-bestmove on the fixed disjoint calibration positions."""
import argparse
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import save, sha
from match import USI, eval_server, Player, opening
from iter0542 import SNAPSHOT, CHECKPOINT


def sample(cpu, out):
    if sha(SNAPSHOT) != CHECKPOINT:
        raise ValueError('unexpected checkpoint digest')
    os.sched_setaffinity(0,[cpu])
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[k]='1'
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    ref=Player('./chushogi-gen','')
    try:
        with eval_server(str(SNAPSHOT),out) as port:
            engine=USI('./chushogi-az')
            try:
                engine.send('usi')
                engine.read('usiok',time.monotonic()+10)
                opts=dict(Eval='pipe', EvalPort=port, Sims=1000000, Batch=1, MateNodes=5000,
                          ProbeDepth=3, ProbeNodes=2000, OpeningSamplingPlies=0,
                          PerpetualCheckGuard='false', Seed=265420, Rules='lishogi')
                for key,val in opts.items():
                    engine.send(f'setoption name {key} value {val}')
                engine.ready()
                engine.send('usinewgame')
                engine.send('position startpos')
                engine.send('go nodes 2')
                engine.read('bestmove',time.monotonic()+20)
                for plies in (10,11,24,25):
                    seed=265420+plies
                    moves,_=opening(ref,plies,seed)
                    for ms in (250,1000):
                        engine.send('position startpos moves '+' '.join(moves))
                        engine.ready()
                        start=time.monotonic()
                        engine.send(f'go movetime {ms}')
                        answer,stats=engine.read('bestmove',start+10)
                        records.append(dict(n=plies,seed=seed,ms=ms,
                                            elapsed_ms=round(1000*(time.monotonic()-start),2),
                                            move=answer,**stats))
            finally:
                engine.close()
    finally:
        ref.close()
    save(out/'timing.json',records)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cpu',type=int)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    sample(args.cpu,args.out)
