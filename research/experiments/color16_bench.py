"""Benchmark color16 versus the signed pilot on one CPU and the existing held-out audit."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import save, sha
from teacher_labels import audit


def measure(path, fixtures):
    search = subprocess.run(['./ab-lab', 'bench', '3', '1', '0', path, '1'],
                            input=''.join(fixtures[8:20]), capture_output=True, text=True, check=True)
    counts = [line.split() for line in search.stdout.splitlines()]
    nodes = sum(int(row[2]) for row in counts)
    micros = sum(int(row[5]) for row in counts)
    evaluation = subprocess.run(['./ab-lab', 'evalbench', path], input=''.join(fixtures),
                                capture_output=True, text=True, check=True)
    edges, incremental, refresh = map(int, re.findall(r'\d+', evaluation.stdout))
    return dict(nodes=nodes, search_us=micros, nps=nodes*1e6/micros, edges=edges,
                make_eval_undo_ns=incremental, copy_refresh_eval_ns=refresh)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('audit_dir', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--cpu', type=int, default=4)
    args = p.parse_args()
    os.sched_setaffinity(0, [args.cpu])
    fixture_file = Path('tests/perft_cases.tsv')
    fixtures = fixture_file.read_text().splitlines(keepends=True)
    phase_files = [args.audit_dir/f'phase-{i}.json' for i in range(3)]
    groups = [[r for r in json.loads(f.read_text()) if abs(r['deeper'])<25000] for f in phase_files]
    models = ['research/models/pilot.nnue', 'research/models/color16.nnue']
    samples = {path: [] for path in models}
    for repeat in range(8):
        for path in (models if repeat % 2 == 0 else reversed(models)):
            samples[path].append(measure(path, fixtures))
    report = dict(cpu=args.cpu, lab=sha('ab-lab'), engine=sha('chushogi-ab'), fixtures=sha(fixture_file),
                  audit_files=[sha(f) for f in phase_files], audit_positions=sum(map(len,groups)), models={})
    for path, rows in samples.items():
        report['models'][path] = dict(sha256=sha(path), audit_mae=audit(path, groups), samples=rows,
                                      medians={k:statistics.median(s[k] for s in rows) for k in rows[0]})
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save(args.out, report)


if __name__=='__main__':
    main()
