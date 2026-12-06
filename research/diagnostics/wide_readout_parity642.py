"""Exercise all 1,023 learned output channels with an exactly equivalent playing evaluation."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research'))
import capped_readout as fine
from common import save, sha
from train import FEATURES


def expand(narrow,path):
    if narrow[:18]!=b'CHUNN005'+struct.pack('<5H',1,16,FEATURES,256,2048):
        raise ValueError('expected the fine signed-16 export')
    rows = np.frombuffer(narrow,dtype='<i2',offset=18).reshape(FEATURES+1,16)
    readout = rows[-1].astype(np.int64)
    if readout[0]%16:
        raise ValueError('material coefficient cannot be converted exactly')
    active = np.flatnonzero(readout[1:])+1
    magnitudes = np.abs(readout[active])
    if magnitudes.sum()<1023:
        raise ValueError('too few integer readout units for a 1,023-way split')
    # Duplicate the most heavily weighted columns first. Preserve each signed coefficient sum.
    copies = np.ones(len(active),dtype=int)
    while copies.sum()<1023:
        copies[np.argmax(magnitudes/copies)]+=1
    columns = np.repeat(active,copies)
    weights = []
    for ch,count in zip(active,copies):
        q,r = divmod(abs(int(readout[ch])),int(count))
        weights.extend([np.sign(readout[ch])*(q+1)]*r + [np.sign(readout[ch])*q]*(count-r))
    table = rows[:-1,np.r_[0,columns]]
    head = fine.export(path,table,int(readout[0])//16,np.asarray(weights)/2048)
    if np.count_nonzero(head[1:])!=1023 or any(sum(head[1:][columns==c].astype(int))!=readout[c] for c in active):
        raise ValueError('split did not preserve the integer dot product')
    return int(np.abs(head[1:].astype(int)).sum())


def native_scores(binary,model,sfens):
    commands = ['setoption name EvalFile value '+str(model)]
    for sfen in sfens:
        commands.extend(['position sfen '+sfen,'eval'])
    lines = subprocess.check_output([binary],input='\n'.join(commands+['quit','']),text=True).splitlines()
    if len(lines)!=len(sfens) or any(not line.startswith('eval ') for line in lines):
        raise ValueError('native evaluation failed')
    return [int(line.split()[1]) for line in lines]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    source = ROOT/'research/results/readout-precision642/fine-1234200.nnue'
    flags = '-O2 -std=c++17 -Wall -Wextra -DCHU_NNUE_WIDE_WIDTH=1024'
    with tempfile.TemporaryDirectory() as temp:
        build = Path(temp)
        for name in ('Makefile','src','tests'):
            (build/name).symlink_to(ROOT/name)
        subprocess.run(['make','-s','chushogi-ab','ab-tests','CXX=g++','CXXFLAGS='+flags],cwd=build,check=True)
        path = build/'equivalent-1024.nnue'
        budget = expand(source.read_bytes(),path)
        sfens = [line.split('\t')[0] for line in (ROOT/'tests/perft_cases.tsv').read_text().splitlines()]
        old = native_scores(ROOT/'chushogi-ab',source,sfens)
        if native_scores(build/'chushogi-ab',path,sfens)!=old:
            raise ValueError('wide split changed a fixture score')
        subprocess.run([sys.executable,ROOT/'tests/ab_export_test.py',path],cwd=build,check=True)
        checks = subprocess.check_output([build/'ab-tests',path],cwd=build,text=True).strip()
        result = dict(width=1024,nonzero_residuals=1023,physical_cap_cp=100*fine.RESIDUAL_BUDGET/2048,
            realized_cap_cp=100*budget/2048,fixtures=len(sfens),checks=checks,bytes=path.stat().st_size,
            source=sha(source),network=sha(path),driver=sha(__file__),exporter=sha(fine.__file__),
            wide_engine=sha(build/'chushogi-ab'),wide_tests=sha(build/'ab-tests'),narrow_engine=sha(ROOT/'chushogi-ab'),
            compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],flags=flags,
            cpu=sorted(os.sched_getaffinity(0)))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    save(args.output,result)
    print(checks)
    print('All 1,023 residual weights are active and all',len(sfens),'native scores equal the fitted width-16 scores.')


if __name__=='__main__':
    main()
