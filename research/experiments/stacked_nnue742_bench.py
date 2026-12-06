"""Benchmark the 32x32 head against the matched 8-unit control."""
import json
import platform
import re
import statistics
import subprocess
from pathlib import Path

import stacked_nnue742 as exp
import scale742_fit as source
from common import save, sha


def compile_lab():
    src = ['src/types.cpp', 'src/position.cpp', 'src/sfen.cpp', 'src/usi.cpp',
           'src/movegen.cpp', 'src/status.cpp', 'src/ab/state.cpp',
           'src/ab/search.cpp', 'src/ab/solve.cpp']
    flags = ['-O2', '-std=c++17', '-Wall', '-Wextra', '-DCHU_NNUE_WIDE_WIDTH=1024']
    subprocess.run(['g++', *flags, '-pthread', '-Isrc', '-o', str(exp.BUILD / 'ab-lab'),
                    *src, 'research/lab.cpp'], cwd=source.data.ROOT, check=True)


def run_eval(binary, net, roots):
    result = subprocess.check_output([str(binary), 'evalbench', str(net)],
                                     input='\n'.join(roots) + '\n', text=True,
                                     cwd=source.data.ROOT)
    match = re.fullmatch(r'(\d+) updates, make/eval/undo (\d+) ns, copy/apply/refresh/eval (\d+) ns\n?', result)
    if not match:
        raise ValueError('unexpected evalbench output: ' + result)
    return dict(updates=int(match[1]), incremental_ns=int(match[2]), refresh_ns=int(match[3]))


def run_search(binary, net, roots):
    out = subprocess.check_output([str(binary), 'bench', '1', '0', '0', str(net), '1', '0'],
                                  input='\n'.join(roots) + '\n', text=True,
                                  cwd=source.data.ROOT)
    rows = [[int(v) if i < 6 else v for i, v in enumerate(line.split('\t'))]
            for line in out.splitlines()]
    if len(rows) != len(roots) or any(len(r) != 7 for r in rows):
        raise ValueError('unexpected fixed-depth search output')
    return dict(positions=len(rows), nodes=sum(r[2] for r in rows),
                elapsed_us=sum(r[5] for r in rows))


def main():
    fixture = source.read(source.data.ROOT / 'research/results/sibling-pilot642/width-cost.json')
    roots = fixture['roots']
    compile_lab()
    nets = {}
    for seed in exp.SEEDS:
        nets[str(seed)] = {
            'wide': exp.RUN / f'32x32-u3648/{seed}/candidate.nnue',
            'control': source.RUN / f'fit/full/{seed}/step-3648.nnue',
        }
    evals = {s: {'wide': [], 'control': []} for s in nets}
    # Rotate order to reduce clock and temperature bias.
    order = [(str(seed), side) for rep in range(4) for seed in exp.SEEDS
             for side in (('wide', 'control') if rep % 2 == 0 else ('control', 'wide'))]
    for seed, side in order:
        evals[seed][side].append(run_eval(exp.BUILD/'ab-lab', nets[seed][side], roots))
    search = {s: {'wide': [], 'control': []} for s in nets}
    for rep in range(4):
        for seed in exp.SEEDS:
            sides = ('wide', 'control') if rep % 2 == 0 else ('control', 'wide')
            for side in sides:
                search[str(seed)][side].append(run_search(exp.BUILD/'ab-lab', nets[str(seed)][side], roots))
    result = dict(protocol='stacked-32x32 versus single-layer-8, matched seed, 3,648 updates',
        cpu=platform.processor(), cpuinfo=next((line.split(':',1)[1].strip() for line in
            Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')), 'unknown'),
        compiler=subprocess.check_output(['g++','--version'], text=True).splitlines()[0],
        flags='-O2 -std=c++17 -Wall -Wextra -DCHU_NNUE_WIDE_WIDTH=1024',
        source_comparison=sha(exp.OUT/'architecture-comparison.json'), fixture=sha(source.data.ROOT/'research/results/sibling-pilot642/width-cost.json'),
        roots=roots, depth=1, qdepth=0, pvs=False, threads=1,
        network_hashes={s:{k:sha(p) for k,p in v.items()} for s,v in nets.items()},
        evalbench=evals, fixed_depth_search=search, binary=sha(exp.BUILD/'ab-lab'))
    # Attach per-seed medians and avoid treating node-count differences as NPS.
    result['summary'] = {}
    for seed in nets:
        def med(rows, key): return statistics.median(row[key] for row in rows)
        wide, control = evals[seed]['wide'], evals[seed]['control']
        sw, sc = search[seed]['wide'], search[seed]['control']
        result['summary'][seed] = dict(
            incremental_update_ns=dict(wide=med(wide,'incremental_ns'), control=med(control,'incremental_ns'),
                                       ratio=med(control,'incremental_ns')/med(wide,'incremental_ns')),
            refresh_eval_ns=dict(wide=med(wide,'refresh_ns'), control=med(control,'refresh_ns'),
                                 ratio=med(control,'refresh_ns')/med(wide,'refresh_ns')),
            fixed_search_nodes=dict(wide=med(sw,'nodes'),control=med(sc,'nodes')),
            fixed_search_us=dict(wide=med(sw,'elapsed_us'),control=med(sc,'elapsed_us'),
                                 ratio=med(sc,'elapsed_us')/med(sw,'elapsed_us')))
    save(exp.OUT/'throughput.json', result)
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
