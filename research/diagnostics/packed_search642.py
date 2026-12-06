"""Benchmark the original wide exports against their lossless 16-slot representations."""
from contextlib import ExitStack, closing
from pathlib import Path
import os
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments'))
import channel_use642 as audit
from common import save, sha
from match import USI


def measured(engine, moves):
    engine.send('position startpos moves '+' '.join(moves))
    engine.ready()
    start = time.monotonic()
    engine.send('go nodes 170000')
    move,info = engine.read('bestmove', start+120)
    elapsed = time.monotonic()-start
    # guardus is measured CPU wall time; all other search counters must agree.
    info.pop('guardus')
    return dict(move=move.split()[1], counters=info, seconds=elapsed)


def main():
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,[cpu])
    cfg = audit.read(audit.MATCH)
    snap = audit.ROOT/'research/runs/search-budget642/snapshot'
    results = []
    for row in cfg['openings'][:12]:
        seed = row['fit_seed']
        rec = audit.read(audit.OUT/f'original-w1024-s{seed}.json')
        paths = {1024:snap/cfg['networks']['1024'][str(seed)],16:audit.STAGE/f'packed-s{seed}.nnue'}
        if (sha(paths[1024]),sha(paths[16])) != (rec['network'],rec['packed']['sha256']):
            raise ValueError('Benchmark exports changed')
        with ExitStack() as stack:
            engines = {}
            for width,net in paths.items():
                binary = cfg['engines'][str(width)]
                if sha(snap/binary) != cfg['files'][binary]:
                    raise ValueError('Benchmark binary changed')
                engine = stack.enter_context(closing(USI(str(snap/binary))))
                engine.send('usi')
                engine.read('usiok',time.monotonic()+10)
                for k,v in [('EvalFile',str(net)),*cfg['options'].items()]:
                    engine.send(f'setoption name {k} value {v}')
                engine.ready()
                engine.send('usinewgame')
                engines[width] = engine
            for repeat in range(2):
                order = (16,1024) if (row['pair']+repeat)%2==0 else (1024,16)
                sample = {w:measured(engines[w],row['moves']) for w in order}
                a,b = sample[16],sample[1024]
                if (a['move'],a['counters']) != (b['move'],b['counters']):
                    raise ValueError('Packed search differs at same work')
                results.append(dict(pair=row['pair'],seed=seed,repeat=repeat,order=order,results=sample))
    times = {w:sum(r['results'][w]['seconds'] for r in results) for w in (16,1024)}
    save(audit.OUT/'packed-search.json',dict(driver=sha(__file__),schedule=sha(audit.MATCH),cpu=cpu,
         nodes=170000, total_time_ratio=times[1024]/times[16], samples=results,
         median_ms={w:1000*statistics.median(r['results'][w]['seconds'] for r in results) for w in times}))
    print('Verified',len(results),'paired traces; original/packed elapsed',times[1024]/times[16])


if __name__=='__main__':
    main()
