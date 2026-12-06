"""Mute each exported output coefficient separately and measure changes in the native integer score."""
from itertools import combinations
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments'))
import channel_use642 as audit
from common import save, sha


def scores(total):
    return -np.sign(total) * np.minimum(24000, np.abs(total)*100//(256*2048))


def sibling_indices(rows):
    pairs = []
    for i, row in enumerate(rows):
        ordinary = [(j,c) for j,c in enumerate(row['children']) if audit.train.base.fit.ordinary(c)]
        for (j,c),(k,d) in combinations(ordinary,2):
            low,high = (c['labels'][n]['points']-d['labels'][n]['points'] for n in ('64','256'))
            if abs(low)>=.01 and high!=0:
                pairs.append((3*i+j,3*i+k))
    return np.asarray(pairs).T


def measure(path, rows, ids, mask, pairs):
    raw=path.read_bytes()
    width=1024
    weights=np.frombuffer(raw,dtype='<i2',offset=18).reshape(-1,width)
    table=np.zeros(weights.shape,dtype=np.int32)
    table[1:]=weights[:-1]
    terms=[]
    for batch in np.array_split(ids,(len(ids)+15)//16):
        acc=(table[np.abs(batch)]*np.sign(batch)[:,:,None]).sum(axis=1)
        acc[:,0]=acc[:,0].clip(-32768,32768)
        acc[:,1:]=acc[:,1:].clip(-256,256)
        terms.append(acc*weights[-1])
    terms=np.concatenate(terms)
    total=terms.sum(axis=1)
    full=scores(total)
    muted=scores(total[:,None]-terms)
    differences=np.abs(muted[mask]-full[mask,None])
    counts=np.count_nonzero(differences,axis=0)
    max_delta=differences.max(axis=0)
    a,b=pairs
    old_order=np.sign(full[a]-full[b])[:,None]
    new_order=np.sign(muted[a]-muted[b])
    changes=np.count_nonzero(new_order!=old_order,axis=0)
    reversals=np.count_nonzero(new_order*old_order<0,axis=0)

    # Check the baseline plus representative physical knockouts, including the fixed
    # material column and the least/most influential live residuals, in the native binary.
    live=np.flatnonzero(weights[-1,1:])+1
    columns=sorted({0,1,512,1023,int(live[counts[live].argmin()]),int(live[counts[live].argmax()])})
    cwd=Path.cwd()
    try:
        os.chdir(audit.grade.build_dir(width))
        def check(model,expected):
            actual=audit.train.control.cpp_scores(model,rows).ravel()
            if not np.array_equal(actual,expected):
                raise ValueError('Mismatch with native scores: '+str(model))
        check(path,full)
        with TemporaryDirectory() as directory:
            tmp=Path(directory)/'single-muted.nnue'
            for col in columns:
                copy=bytearray(raw)
                offset=len(copy)-2*(width-col)
                copy[offset:offset+2]=bytes(2)
                tmp.write_bytes(copy)
                check(tmp,muted[:,col])
    finally:
        os.chdir(cwd)
    return dict(network=sha(path), native_verified_columns=columns,
                material_changed_positions=int(counts[0]),
                influential_residuals=int(np.count_nonzero(counts[1:])),
                changed_positions_per_residual=counts[1:].tolist(),
                max_cp_change_per_residual=max_delta[1:].tolist(),
                residuals_changing_any_sibling_order=int(np.count_nonzero(changes[1:])),
                residuals_strictly_reversing_any_sibling_order=int(np.count_nonzero(reversals[1:])),
                changed_residuals_per_position_percentiles=np.percentile(np.count_nonzero(
                    differences[:,1:],axis=1),[0,50,100]).tolist())


def main():
    study,_,_,_,_,val,_,rows=audit.fit.prepare()
    if study!=audit.read(audit.fit.OUT/'fit/config.json'):
        raise ValueError('Validation data changed')
    ids=val[0].numpy().reshape(-1,val[0].shape[-1])
    mask=val[2].numpy().ravel()
    pairs=sibling_indices(rows)
    if mask.sum()!=1069 or pairs.shape!=(2,463):
        raise ValueError('Unexpected validation population')
    results={}
    for arm,folder in [('original',audit.fit.RUN/'epoch-32'),('rescaled',audit.STAGE)]:
        for seed in audit.SEEDS:
            tag=audit.train.name(1024,seed)
            p=folder/(tag+'.nnue')
            if sha(p)!=audit.read(audit.OUT/f'{arm}-{tag}.json')['network']:
                raise ValueError('Wrong export')
            key=f'{arm}-{seed}'
            r=results[key]=measure(p,rows,ids,mask,pairs)
            print(key,r['influential_residuals'],np.percentile(r['changed_positions_per_residual'],[0,50,100]),
                  'cp',max(r['max_cp_change_per_residual']),'order',r['residuals_changing_any_sibling_order'],
                  r['residuals_strictly_reversing_any_sibling_order'],'per position',r['changed_residuals_per_position_percentiles'],
                  'material',r['material_changed_positions'],flush=True)
    save(audit.OUT/'channel-influence.json',dict(driver=sha(__file__),fit=sha(audit.fit.OUT/'fit/config.json'),
         validation_children=int(mask.sum()), sibling_pairs=pairs.shape[1],results=results))


if __name__=='__main__':
    main()
