"""Measure overlap of exported residual-channel outputs on the fixed validation children."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import channel_use642 as audit
from common import save, sha


def spectrum(weights, ids):
    active = np.flatnonzero(weights[-1,1:])+1
    table = np.zeros((len(weights),len(active)),dtype=np.int32)
    table[1:] = weights[:-1,active]
    values = []
    for batch in np.array_split(ids, (len(ids)+15)//16):
        sums = (table[np.abs(batch)]*np.sign(batch)[:,:,None]).sum(1)
        values.append(sums.clip(-256,256)*weights[-1,active])
    features = np.concatenate(values).astype(float)
    features -= features.mean(0)
    variance = np.linalg.svd(features,compute_uv=False)**2
    share = variance/variance.sum()
    return dict(live=len(active), first_pc_fraction=share[0],
                components_for_90pct=int(np.searchsorted(np.cumsum(share),.90)+1),
                effective_dimension=1/float(share@share))


def main():
    study,cfg,original,_,_,val,_,rows = audit.fit.prepare()
    if study != audit.read(audit.fit.OUT/'fit/config.json'):
        raise ValueError('Validation tensors changed')
    ids = val[0][val[2]].numpy()
    items = {}
    for arm in ('original','rescaled'):
        for w in (16,1024):
            for seed in audit.SEEDS:
                tag=audit.train.name(w,seed)
                folder=audit.fit.RUN/'epoch-32' if arm=='original' else audit.STAGE
                p=folder/(tag+'.nnue')
                if sha(p)!=audit.read(audit.OUT/(arm+'-'+tag+'.json'))['network']:
                    raise ValueError('Wrong export')
                weights=np.frombuffer(p.read_bytes(), dtype='<i2', offset=18).reshape(-1,w)
                items[arm+'-'+tag]=spectrum(weights,ids)
                if arm=='rescaled' and w==1024:
                    # Same positions and final output weights; reconstruct only the input initialization.
                    init=weights.copy()
                    init[:-1,1:16]=original[:-1,1:]
                    init[:-1,16:]=np.random.default_rng(seed).integers(-8,9,size=init[:-1,16:].shape)
                    items['initial-table-final-head-'+tag]=spectrum(init,ids)
    save(audit.OUT/'activity.json',dict(driver=sha(__file__), children=len(ids),
         method='SVD of centered clipped integer channel activations times signed output weights',
         results=items))
    loss_audit=audit.fit.loss_audit
    loss_by_arm={}
    for arm,folder in [('original',audit.fit.RUN),('rescaled',audit.RUN),('double-cap',audit.RUN/'double-cap')]:
        totals=[]
        for seed in audit.SEEDS:
            tag=audit.train.name(1024,seed)
            ckpath=folder/tag/'last.pt'
            recpath=(audit.OUT/arm/(tag+'.json') if arm=='double-cap' else audit.OUT/(arm+'-'+tag+'.json'))
            rec=audit.read(recpath)
            if sha(ckpath)!=rec['checkpoint']:
                raise ValueError('Wrong float checkpoint')
            by_game=loss_audit.totals(ckpath,val,rows,original,cfg)
            if abs(loss_audit.pooled(by_game.sum(0),cfg)-rec['validation']['pooled'])>1e-6:
                raise ValueError('Float validation objective failed to reproduce')
            totals.append(by_game)
        loss_by_arm[arm]=np.mean(totals,axis=0)
    original_loss=loss_by_arm['original']
    samples=np.random.default_rng(1774200).integers(len(original_loss),size=(10000,len(original_loss)))
    changes={}
    for arm in ('rescaled','double-cap'):
        comp=loss_by_arm[arm]
        if not np.allclose(comp[:,[1,3]],original_loss[:,[1,3]]):
            raise ValueError('Different game denominators in loss audit')
        diff=comp-original_loss
        diff[:,[1,3]]=original_loss[:,[1,3]]
        draws=loss_audit.pooled(diff[samples].sum(1),cfg)
        changes[arm]=dict(delta=loss_audit.pooled(diff.sum(0),cfg),paired95=np.quantile(draws,[.025,.975]).tolist())
    save(audit.OUT/'validation-loss.json',dict(driver=sha(__file__), bootstrap=1774200,changes=changes))
    for k,v in items.items():
        print(k,v)


if __name__=='__main__':
    main()
