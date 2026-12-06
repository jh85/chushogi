"""Measure whether each residual input affects an exported eight-unit readout."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
import nonlinear_fit642 as fit
import nonlinear_match642 as match
from common import save, sha


def score(total):
    return -np.sign(total)*np.minimum(24000,np.abs(total)*100//(256*2048))


def measure(seed,rows,val):
    path=match.SNAP/f'nonlinear-{seed}.nnue'
    raw=path.read_bytes()
    if not raw.startswith(fit.HEADER) or sha(path)!=fit.read(fit.OUT/(fit.train.name(1024,seed)+'.json'))['network']:
        raise ValueError('Wrong export')
    data=np.frombuffer(raw,dtype='<i2',offset=len(fit.HEADER))
    flat,material,mixing,bias,head=np.split(data,np.cumsum([fit.ROWS*1024,1,8*1023,8]))
    mix=mixing.astype(np.int64).reshape(8,1023).T
    table=np.zeros((fit.ROWS+1,1024),dtype=np.int32)
    table[1:]=flat.reshape(-1,1024)
    ids=val[0].numpy().reshape(-1,val[0].shape[-1])
    mask=val[2].numpy().ravel()
    original,muted,gate_changes,gate_values=[],[],[],[]
    for b in np.array_split(ids,(len(ids)+15)//16):
        a=(table[np.abs(b)]*np.sign(b)[:,:,None]).sum(1)
        x=a[:,1:].clip(-256,256)
        z=x@mix+bias.astype(np.int64)*1024
        gates=2*(z.clip(0,256*1024)//1024)-256
        base=a[:,0].clip(-32768,32768)*material.item()
        gate_values.append(gates)
        total=base+gates@head
        original.append(score(total))
        gate_changes.append(score(total[:,None]-gates*head)!=score(total)[:,None])
        left=z[:,None,:]-x[:,:,None]*mix[None,:,:]
        muted.append(score(base[:,None]+(2*(left.clip(0,256*1024)//1024)-256)@head))
    full=np.concatenate(original)
    knocked=np.concatenate(muted)
    if not np.array_equal(match.natives(path,rows).ravel(),full):
        raise ValueError('Full native score mismatch')
    delta=np.abs(full[mask,None]-knocked[mask])
    counts=np.count_nonzero(delta,axis=0)
    cols=sorted({int(counts.argmin()),int(counts.argmax()),511})
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)/'muted.nnue'
        for col in cols:
            blob=bytearray(raw)
            for i in range(8):
                pos=len(fit.HEADER)+2*(fit.ROWS*1024+1+i*1023+col)
                blob[pos:pos+2]=bytes(2)
            dest.write_bytes(blob)
            if not np.array_equal(match.natives(dest,rows).ravel(),knocked[:,col]):
                raise ValueError('Native column ablation mismatch')
    activations=np.concatenate(gate_values)[mask]
    return dict(network=sha(path),ordinary_children=int(mask.sum()),
                gate_clipped_fraction_by_unit=(np.abs(activations)==256).mean(0).tolist(),residuals_changing_any_score=int((counts>0).sum()),
                changed_positions_per_residual_min_median_max=np.percentile(counts,[0,50,100]).tolist(),
                max_abs_cp_change=int(delta.max()), changed_positions_by_gate=np.count_nonzero(
                    np.concatenate(gate_changes)[mask],axis=0).tolist(),native_checked_residuals=[c+1 for c in cols])


@torch.inference_mode()
def float_saturation(model,val):
    ids,_,active=val
    low=high=total=0
    for i in range(0,len(ids),16):
        x=ids[i:i+16]
        h=(model.table[x.abs()]*x.sign().unsqueeze(-1)).sum(-2).clamp(-1,1)
        pre=torch.nn.functional.linear(h,model.mixing,model.bias)[active[i:i+16]]
        low+=int((pre<=0).sum())
        high+=int((pre>=1).sum())
        total+=pre.numel()
    return dict(low=low/total,high=high/total,interior=(total-low-high)/total)


def main():
    cfg,_,original,_,_,val,_,rows=fit.fit.prepare()
    if cfg!=fit.read(fit.fit.OUT/'fit/config.json'):
        raise ValueError('Validation data changed')
    results={}
    for seed in fit.SEEDS:
        r=results[seed]=measure(seed,rows,val)
        model=fit.Mixer(original,seed)
        r['float_gates_initial']=float_saturation(model,val)
        tag=fit.train.name(1024,seed)
        path=fit.RUN/(tag+'.pt')
        if sha(path)!=fit.read(fit.OUT/(tag+'.json'))['checkpoint']:
            raise ValueError('Wrong float endpoint')
        ck=torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model'])
        r['float_gates_final']=float_saturation(model,val)
    save(fit.OUT/'influence.json',dict(driver=sha(__file__),results=results))


if __name__=='__main__':
    main()
