"""Benchmark the 2,048-wide 32x32 head against matched 1,024-wide controls."""
import json
import platform
import re
import statistics
import subprocess
from pathlib import Path

import stacked_nnue742 as exp
import scale742_fit as source
from common import save, sha


def compile_lab(width):
    src = ['src/types.cpp', 'src/position.cpp', 'src/sfen.cpp', 'src/usi.cpp',
           'src/movegen.cpp', 'src/status.cpp', 'src/ab/state.cpp',
           'src/ab/search.cpp', 'src/ab/solve.cpp']
    flags = ['-O2', '-std=c++17', '-Wall', '-Wextra', f'-DCHU_NNUE_WIDE_WIDTH={width}']
    subprocess.run(['g++', *flags, '-pthread', '-Isrc', '-o', str(exp.BUILD / f'ab-lab-ft{width}'),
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
    compile_lab(1024)
    compile_lab(2048)
    nets = {}
    seeds = (1234210, 1234211, 1234212)
    for seed in seeds:
        nets[str(seed)] = {
            'wide': exp.RUN / f'ft2048-32x32-u3648/{seed}/candidate.nnue',
            'control': exp.RUN / f'32x32-u3648/{seed-10}/candidate.nnue',
        }
    evals = {s: {'wide': [], 'control': []} for s in nets}
    # Rotate order to reduce clock and temperature bias.
    order = [(str(seed), side) for rep in range(4) for seed in seeds
             for side in (('wide', 'control') if rep % 2 == 0 else ('control', 'wide'))]
    for seed, side in order:
        width = 2048 if side == 'wide' else 1024
        evals[seed][side].append(run_eval(exp.BUILD/f'ab-lab-ft{width}', nets[seed][side], roots))
    search = {s: {'wide': [], 'control': []} for s in nets}
    for rep in range(4):
        for seed in seeds:
            sides = ('wide', 'control') if rep % 2 == 0 else ('control', 'wide')
            for side in sides:
                width = 2048 if side == 'wide' else 1024
                search[str(seed)][side].append(run_search(exp.BUILD/f'ab-lab-ft{width}', nets[str(seed)][side], roots))
    result = dict(driver=sha(__file__), protocol='ft2048 32x32 versus ft1024 32x32, matched update count',
        cpu=platform.processor(), cpuinfo=next((line.split(':',1)[1].strip() for line in
            Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')), 'unknown'),
        compiler=subprocess.check_output(['g++','--version'], text=True).splitlines()[0],
        flags_by_width={str(w):f'-O2 -std=c++17 -Wall -Wextra -DCHU_NNUE_WIDE_WIDTH={w}' for w in (1024,2048)},
        fixture=sha(source.data.ROOT/'research/results/sibling-pilot642/width-cost.json'),
        roots=roots, depth=1, qdepth=0, pvs=False, threads=1,
        network_hashes={s:{k:sha(p) for k,p in v.items()} for s,v in nets.items()},
        binaries={str(w):sha(exp.BUILD/f'ab-lab-ft{w}') for w in (1024,2048)},
        evalbench=evals, fixed_depth_search=search)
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
    save(exp.OUT/'throughput-ft2048.json', result)
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
