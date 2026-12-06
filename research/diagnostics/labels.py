"""Paired evaluator error against a deeper search on unseen legal trajectories."""
import argparse
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import manifest, save, sha
from match import USI
from train import features

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('training', type=Path)
p.add_argument('heldout', type=Path)
p.add_argument('out', type=Path)
p.add_argument('--seed', type=int, default=9090)
a = p.parse_args()
net = 'research/models/pilot.nnue'
manifest(a.out, dict(seed=a.seed, audit=sha(__file__), net=sha(net), teacher=sha('./ab-lab'),
                     training=json.loads((a.training/'config.json').read_text()),
                     heldout=json.loads((a.heldout/'config.json').read_text()),
                     label='handcrafted depth 2 QDepth 2, SFEN root, prior occurrences unknown',
                     optional_mate_scores='excluded', samples_per_phase=64))
seen = {tuple(features(row.split('\t')[0])) for file in a.training.glob('*.tsv')
        for row in file.read_text().splitlines()}
bins = [[], [], []]
for file in sorted(a.heldout.glob('*.tsv')):
    for row in file.read_text().splitlines():
        sfen, raw, shallow = row.split('\t')
        key = tuple(features(sfen))
        if key in seen or abs(int(shallow)) >= 25000:
            continue
        seen.add(key)
        ply = int(sfen.split()[-1])-1
        bins[int(ply >= 100) + int(ply >= 250)].append((sfen, int(raw), int(shallow)))
rng = random.Random(a.seed)
eng = USI('./chushogi-ab')
try:
    eng.send('setoption name EvalFile value '+net)
    summary = []
    for phase, group in enumerate(bins):
        chosen = rng.sample(group, min(64,len(group)))
        run = subprocess.run(['./ab-lab','bench','2','2','0'],
                             input=''.join(sfen+'\n' for sfen,_,_ in chosen),
                             capture_output=True, text=True, check=True)
        records = []
        for (sfen,raw,shallow),line in zip(chosen,run.stdout.splitlines(),strict=True):
            score = int(line.split()[1])
            eng.send('position sfen '+sfen)
            eng.send('eval')
            nn = int(eng.read('eval',time.monotonic()+2)[0].split()[1])
            records.append(dict(sfen=sfen,hand=raw,nnue=nn,shallow=shallow,deeper=score))
        save(a.out/f'phase-{phase}.json', records)
        eligible = [r for r in records if abs(r['deeper']) < 25000]
        summary.append(dict(n=len(eligible), sampled=len(records), **{
            k:statistics.mean(abs(r[k]-r['deeper']) for r in eligible)/100
            for k in ('hand','nnue','shallow')}))
    save(a.out/'summary.json', summary)
    print(summary)
finally:
    eng.close()
