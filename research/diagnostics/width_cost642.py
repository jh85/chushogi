"""Time equal-valued 16- and 64-wide exports on the same development search trees."""
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'research'))
from common import save, sha
from train import FEATURES

RESULTS = ROOT/'research/results'
NET = RESULTS/'sibling-train642/training/value-ranking.nnue'
ORDER = [16,64,64,16,64,16,16,64]


def main():
    os.chdir(ROOT)
    with (RESULTS/'sibling-train642/training/summary.json').open() as f:
        if sha(NET) != json.load(f)['models']['value-ranking']['sha256']:
            raise ValueError('unexpected control weights')
    raw = NET.read_bytes()
    if raw[:8] != b'CHUNN001':
        raise ValueError('expected a signed 16-wide export')
    narrow = np.frombuffer(raw[8:],dtype='<i2').reshape(FEATURES+1,16)
    wide = np.zeros((FEATURES+1,64),dtype='<i2')
    wide[:,:16] = narrow
    fixture = RESULTS/'move-ranking642'
    roots = [r['sfen'] for path in sorted(fixture.glob('[0-9]*.json')) for r in json.loads(path.read_text())]
    if len(roots) != 36:
        raise ValueError('incomplete development suite')
    positions = '\n'.join(roots)+'\n'
    reference = None
    timings = {16:[],64:[]}
    with tempfile.TemporaryDirectory() as directory:
        padded = Path(directory)/'padded.nnue'
        padded.write_bytes(b'CHUNN003'+struct.pack('<5H',1,64,FEATURES,256,128)+wide.tobytes())
        for width in ORDER:
            result = subprocess.run(['./ab-lab','bench','3','2','0',str(NET if width==16 else padded)],
                                    input=positions, text=True, capture_output=True, check=True)
            rows = [line.split('\t') for line in result.stdout.splitlines()]
            if len(rows)!=len(roots) or any(len(r)!=7 for r in rows):
                raise ValueError('incomplete search output')
            signatures = [r[:5]+r[6:] for r in rows]
            if reference is None:
                reference = signatures
            if signatures != reference:
                raise ValueError('changed search result, node counts, or TT cutoffs')
            timings[width].append(sum(int(r[5]) for r in rows))
        wide_hash = sha(padded)
    medians = {w:statistics.median(x) for w,x in timings.items()}
    report = dict(roots=roots, order=ORDER, depth=3, qdepth=2, pvs=False, history='empty at each SFEN',
                  fixture='move-ranking642', cpu=sorted(os.sched_getaffinity(0)), nodes=sum(int(r[2]) for r in reference),
                  search_us=timings, median_search_us=medians, wide_throughput_ratio=medians[16]/medians[64],
                  bytes_16=len(raw), bytes_64=18+wide.nbytes, narrow_sha256=sha(NET), wide_sha256=wide_hash,
                  lab_sha256=sha('ab-lab'), driver_sha256=sha(__file__))
    save(RESULTS/'sibling-pilot642/width-cost.json', report)
    print('nodes',report['nodes'],'median us',medians,'wide/narrow throughput',report['wide_throughput_ratio'])


if __name__=='__main__':
    main()
