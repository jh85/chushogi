"""Recompute held-out loss independently from the epoch-16 and epoch-32 float checkpoints."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/experiments'))
import duration642 as trial
from common import save,sha


def totals(checkpoint,validation,rows,original,cfg):
    ck = torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    table,head = ck['table'].numpy(),ck['head'].numpy().astype(float)
    fixed = np.r_[0,original[:-1,0]].astype(float)/256
    ids,targets,mask = (t.numpy() for t in validation)
    per_game = defaultdict(lambda:np.zeros(4))
    for r,x,y,active in zip(rows,ids,targets,mask,strict=True):
        cp = []
        for child in x:
            f = child[child!=0]
            h = (table[np.abs(f)]*np.sign(f)[:,None]).sum(0).clip(-1,1)
            material = (fixed[np.abs(f)]*np.sign(f)).sum().clip(-128,128)*(-float(original[-1,0])*100/128)
            cp.append(material-100*np.dot(h,head))
        g = per_game[r['seed']]
        z = np.array(cp)[active]/cfg['temperature_cp']
        g[0] += (np.logaddexp(0,z)-y[active,1]*z).sum()
        g[1] += active.sum()
        for i,j in trial.train.base.fit.PAIRS:
            if not (active[i] and active[j]):
                continue
            low,high = y[i]-y[j]
            weight = min(1.,abs(low)/.01)*(1 if low*high>0 else .25)*int(high!=0)
            g[2] += weight*np.logaddexp(0,-np.sign(high)*(cp[i]-cp[j])/100)
            g[3] += weight
    return np.stack([per_game[k] for k in sorted(per_game)])


def pooled(a,cfg):
    return a[...,0]/a[...,1]+cfg['ranking_weight']*a[...,2]/a[...,3]


def main():
    torch.set_num_threads(1)
    cfg = trial.source_config()
    _,original,_,_,rows,_ = trial.train.control.prepare()
    validation = trial.train.base.fit.dataset(rows)
    result = {}
    for w in trial.WIDTHS:
        totals_by_epoch = {}
        for ep,folder in [(16,trial.ARCHIVED),(32,trial.RUN)]:
            observations = []
            for seed in trial.train.SEEDS:
                tag = trial.train.name(w,seed)
                record = trial.read(trial.OUT/tag/f'epoch-{ep:02d}.json')
                checkpoint = folder/tag/'last.pt'
                if ep==32 and w==16:
                    checkpoint = folder/'narrow-checkpoints'/(trial.train.base.model_id(16,2,seed)+'.pt')
                a = totals(checkpoint,validation,rows,original,cfg)
                if abs(pooled(a.sum(0),cfg)-record['validation']['pooled'])>1e-6:
                    raise ValueError('independent held-out loss disagreement')
                observations.append(a)
            totals_by_epoch[ep] = np.mean(observations,axis=0)
        a,b = totals_by_epoch[16],totals_by_epoch[32]
        rng = np.random.default_rng(trial.BOOT)
        samples = []
        for _ in range(100):
            games = rng.integers(len(a),size=(100,len(a)))
            samples.extend(pooled(b[games].sum(1),cfg)-pooled(a[games].sum(1),cfg))
        result[str(w)] = dict(epoch32_minus16=pooled(b.sum(0),cfg)-pooled(a.sum(0),cfg),
                             paired95=np.quantile(samples,[.025,.975]).tolist())
    save(trial.OUT/'loss-audit.json',dict(driver=sha(__file__),summary=sha(trial.OUT/'summary.json'),
                                         heldout_games=len({r['seed'] for r in rows}),widths=result))
    print(result)


if __name__=='__main__':
    main()
