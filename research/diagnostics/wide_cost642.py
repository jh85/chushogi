"""Build research-only, zero-padded NNUEs and measure identical searches at five widths."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT/'research/results/supervision-transfer642/models/search-1234200.nnue'
FIXTURE = ROOT/'research/results/sibling-pilot642/width-cost.json'
WIDTHS = [16,64,256,1024,2048]
OPTIONS = '-O2 -std=c++17 -Wall -Wextra'
CPU_TIMER = 'double(std::clock()-tick) * 1e6 / CLOCKS_PER_SEC'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text,old,new):
    if text.count(old)!=1:
        raise ValueError('unexpected source: '+old)
    return text.replace(old,new)


def pad(path,width):
    raw = MODEL.read_bytes()
    if len(raw)!=185640 or raw[:8]!=b'CHUNN001':
        raise ValueError('expected signed-16 feature table and single readout')
    if width==16:
        path.write_bytes(raw)
        return
    with path.open('wb') as f:
        f.write(b'CHUNN003'+struct.pack('<5H',1,width,5800,256,128))
        zeros = bytes(2*(width-16))
        for start in range(8,len(raw),32):
            f.write(raw[start:start+32]+zeros)


def run(cpu):
    os.sched_setaffinity(0,{cpu})
    fixture = json.loads(FIXTURE.read_text())
    positions = fixture['roots'][::3]
    lines = '\n'.join(positions)+'\n'
    results = {w:dict(search_cpu_us=[],search_wall_us=[],evalbench=[]) for w in WIDTHS}
    order = [WIDTHS,WIDTHS[::-1],WIDTHS[2:]+WIDTHS[:2],(WIDTHS[2:]+WIDTHS[:2])[::-1]]
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        shutil.copytree(ROOT/'src',scratch/'src')
        shutil.copyfile(ROOT/'Makefile',scratch/'Makefile')
        (scratch/'research').mkdir()
        lab = (ROOT/'research/lab.cpp').read_text()
        # Record both CPU time and elapsed time for the search, excluding network load and root setup.
        lab = '#include <ctime>\n'+replace_once(lab, 'auto t = std::chrono::steady_clock::now();\n      auto r = search.run(state, limits);',
            'auto t = std::chrono::steady_clock::now();\n      const auto tick = std::clock();\n      auto r = search.run(state, limits);\n      const auto cpuUs = '+CPU_TIMER+';')
        lab = replace_once(lab, "r.hits << '\\t' << us.count()", "r.hits << '\\t' << cpuUs << '\\t' << us.count()")
        (scratch/'research/lab.cpp').write_text(lab)
        header = scratch/'src/ab/state.h'
        original = header.read_text()
        binaries,nets = {},{}
        for w in WIDTHS:
            if w==16 or w>64:
                header.write_text(replace_once(original,'WideWidth = 64','WideWidth = '+str(max(64,w))))
                subprocess.run(['make','-s','ab-lab','CXX=g++','CXXFLAGS='+OPTIONS],cwd=scratch,check=True)
                binary = (scratch/'ab-lab').rename(scratch/f'lab-{max(w,64)}')
            binaries[w] = binary
            nets[w] = scratch/f'{w}.nnue'
            pad(nets[w],w)
            results[w].update(bytes=nets[w].stat().st_size,net_sha256=sha(nets[w]),binary_sha256=sha(binary))
        expected = None
        for j,widths in enumerate(order):
            for w in widths:
                if j==0:
                    cmd = [binaries[w],'evalbench',nets[w]]
                    results[w]['evalbench'].append(subprocess.check_output(cmd,input=lines,text=True).strip())
                cmd = [binaries[w],'bench','2','2','0',nets[w],'1','0']
                rows = [line.split('\t') for line in subprocess.check_output(cmd,input=lines,text=True).splitlines()]
                deterministic = [r[:5]+[r[-1]] for r in rows]
                if len(rows)!=len(positions) or any(len(r)!=8 for r in rows):
                    raise ValueError('unexpected native search output')
                if expected is None:
                    expected = deterministic
                if deterministic!=expected:
                    raise ValueError(f'changed move, score, depth, nodes or TT hits at width {w}')
                results[w]['search_cpu_us'].append(sum(float(r[5]) for r in rows))
                results[w]['search_wall_us'].append(sum(int(r[6]) for r in rows))
        for w,values in results.items():
            for metric in ('cpu','wall'):
                samples = 'search_'+metric+'_us'
                values[metric+'_throughput_ratio'] = statistics.median(results[16][samples])/statistics.median(values[samples])
    sources = [ROOT/'Makefile',ROOT/'research/lab.cpp',*(ROOT/'src').glob('*.h'),
               *(ROOT/'src').glob('*.cpp'),*(ROOT/'src/ab').glob('*.[ch]*')]
    return dict(driver=sha(Path(__file__)),model=sha(MODEL),fixture=sha(FIXTURE),fixture_indices=list(range(0,len(fixture['roots']),3)),
        cpu=cpu,model_cpu=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),
        compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],options=OPTIONS,kernel=platform.release(),
        source_hashes={str(f.relative_to(ROOT)):sha(f) for f in sorted(sources)},depth=2,qdepth=2,threads=1,
        pvs=False,fast_q_leaf=False,guard_nodes=0,order=order,roots=positions,search_fields=['depth','score','nodes','qnodes','tt_hits','move'],
        identical_native_search=expected,total_nodes=sum(int(r[2]) for r in expected),results=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--cpu',type=int,default=1)
    args=parser.parse_args()
    result=run(args.cpu)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(args.output)
    for w,values in result['results'].items():
        print(w,round(values['cpu_throughput_ratio'],3),round(values['wall_throughput_ratio'],3))
