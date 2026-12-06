"""Repeat a fixed, versioned search suite on distinct physical cores."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import subprocess
from common import source_digest, manifest, revision, save, sha

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('out', type=Path)
p.add_argument('--cpus', default='4-7')
p.add_argument('--repeats', type=int, default=5)
a = p.parse_args()
suite = Path('tests/perft_cases.tsv').read_text().splitlines()[8:20]
net = 'research/models/pilot.nnue'
manifest(a.out, dict(cpus=a.cpus, repeats=a.repeats, suite=suite, lab=sha('./ab-lab'),
                     source=revision(), source_digest=source_digest(), net=sha(net), os=platform.platform(), rules='lishogi',
                     repeat=4, cap=1000, seed=None, qdepth=1))
configs = [('baseline',0,'handcrafted',1), ('pvs',1,'handcrafted',1), ('nnue',0,net,1),
           ('dual',0,'handcrafted',2), ('quad',0,'handcrafted',4)]
summary = {}
for name, pvs, evaluator, threads in configs:
    times, counts, rss = [], [], []
    for i in range(a.repeats):
        run = subprocess.run(['/usr/bin/time','-f','%M','taskset','-c',a.cpus,'./ab-lab','bench','3','1',
                              str(pvs),evaluator,str(threads)],input='\n'.join(suite)+'\n',
                             capture_output=True, text=True, check=True)
        rows = [row.split() for row in run.stdout.splitlines()]
        if name=='baseline' and i==0:
            expected = [r[1] for r in rows]
        if evaluator=='handcrafted' and expected != [r[1] for r in rows]:
            raise RuntimeError('search score disagreement')
        times.append(sum(int(r[5]) for r in rows)/1e6)
        counts.append(sum(int(r[2]) for r in rows))
        rss.append(int(run.stderr.strip()))
        (a.out / f'{name}-{i}.tsv').write_text(run.stdout)
    summary[name] = dict(seconds=statistics.median(times), nodes=statistics.median(counts),
                         nps=round(statistics.median(n/t for n,t in zip(counts,times))),
                         peak_kib=max(rss))
save(a.out/'summary.json',summary)
print(json.dumps(summary, indent=2))
