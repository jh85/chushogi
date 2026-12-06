"""Run serial color-reversed USI-Chu games under an elapsed-time deadline."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import platform
import random
import select
import socket
import subprocess
import sys
import time

from common import source_digest, manifest, revision, save, sha
sys.path.append(str(Path(__file__).resolve().parents[1] / 'az'))
from eval_match import INITIAL, PLY_CAP, Player


class USI:
    def __init__(self, binary):
        self.process = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.buffer = b''

    def send(self, command):
        self.process.stdin.write(command.encode() + b'\n')
        self.process.stdin.flush()

    def read(self, prefix, deadline):
        diagnostics = {}
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            if b'\n' not in self.buffer:
                if not select.select([self.process.stdout], [], [], remaining)[0]:
                    raise TimeoutError
                block = os.read(self.process.stdout.fileno(), 8192)
                if not block:
                    raise RuntimeError('engine closed stdout')
                self.buffer += block
                continue
            raw, self.buffer = self.buffer.split(b'\n', 1)
            line = raw.decode().strip()
            if line.startswith('info string error'):
                raise RuntimeError(line)
            if line.startswith('info depth '):
                fields = line.split()
                for key in ('depth', 'nodes', 'qnodes', 'tthits', 'guardprobes', 'guardnodes',
                            'guardunknown', 'guardus', 'guardrejected'):
                    if key in fields:
                        diagnostics[key] = int(fields[fields.index(key)+1])
                if 'guardrejected' in fields:
                    i = fields.index('guardrejected') + 2
                    diagnostics['guardmoves'] = fields[i:i + diagnostics['guardrejected']]
            if line.split()[:1] == [prefix]:
                return line, diagnostics

    def ready(self):
        self.send('isready')
        self.read('readyok', time.monotonic() + 30)

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


@contextmanager
def eval_server(checkpoint, directory):
    if checkpoint is None:
        yield None
        return
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    path = directory / 'eval.log'
    with path.open('w') as log:
        proc = subprocess.Popen([sys.executable, 'az/eval_server.py', '--checkpoint', checkpoint,
                                 '--port', str(port), '--cpu'], stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while '[eval] serving' not in path.read_text():
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f'evaluation server startup failed; see {path}')
                time.sleep(.1)
            if '[eval] loaded' not in path.read_text():
                raise ValueError('server did not load checkpoint')
            yield port
        finally:
            proc.kill()
            proc.wait()


def opening(ref, n, seed):
    rng = random.Random(seed)
    while True:
        ref.cmd(f'position sfen {INITIAL}', 'ok')
        moves = []
        seen = Counter([' '.join(INITIAL.split()[:3])])
        for _ in range(n):
            m = rng.choice(sorted(ref.cmd('legal', 'legal').split()))
            ref.cmd('move ' + m, 'ok')
            moves.append(m)
            key = ' '.join(ref.cmd('sfen', 'sfen').split()[:3])
            seen[key] += 1
            if ref.cmd('status', 'status') != 'playing' or seen[key] >= 4:
                break
        else:
            return moves, seen


def game(a, ref, pair, side_a, port):
    # Pair zero starts at the initial position. Tuning can diversify every pair.
    n = a.opening if pair or a.all_openings else 0
    moves, seen = opening(ref, n, a.seed + pair)
    trace = []
    with ExitStack() as stack:
        players = []
        for label, options in ((a.a, a.opt_a), (a.b, a.opt_b)):
            az = label == 'az'
            p = USI('./chushogi-az' if az else './chushogi-ab')
            stack.callback(p.close)
            p.send('usi')
            p.read('usiok', time.monotonic()+10)
            opts = (dict(Eval='pipe', EvalPort=port, Sims=a.az_sims, Batch=a.az_batch, MateNodes=a.az_mate_nodes,
                         ProbeDepth=a.az_probe_depth, ProbeNodes=a.az_probe_nodes, PerpetualCheckGuard='false', OpeningSamplingPlies=0,
                         Seed=a.seed+pair+1, Rules='lishogi') if az else
                    dict(EvalFile=label, QDepth=a.qdepth))
            for option in options:
                name, val = option.split('=', 1)
                if az or name not in ('QDepth', 'PVS', 'Advance', 'FastQLeaf', 'RootGuardNodes'):
                    raise ValueError(f'unsupported experiment option {name}')
                opts[name] = val
            for k, v in opts.items():
                p.send(f'setoption name {k} value {v}')
            p.ready()
            p.send('usinewgame')
            players.append(p)
        while True:
            stm = len(moves) % 2
            p = players[int(stm != side_a)]
            p.send('position startpos' + (' moves ' + ' '.join(moves) if moves else ''))
            p.ready()
            start = time.monotonic()
            p.send(f'go movetime {a.ms}')
            try:
                answer, stats = p.read('bestmove', start + (a.ms+a.grace)/1000)
            except TimeoutError:
                reason, winner = 'time', 1-stm
                break
            stats['us'] = round((time.monotonic()-start)*1e6)
            trace.append(stats)
            move = answer.split()[1]
            if move == 'resign':
                winner, reason = 1-stm, 'resign'
                break
            ref.cmd('move ' + move, 'ok')
            moves.append(move)
            status = ref.cmd('status', 'status').split()
            key = ' '.join(ref.cmd('sfen', 'sfen').split()[:3])
            seen[key] += 1
            if status[0] != 'playing':
                reason = status[0]
                winner = {'sente':0, 'gote':1}.get(status[-1])
                break
            if seen[key] >= 4 or len(moves) >= PLY_CAP:
                winner, reason = None, 'repetition' if seen[key] >= 4 else 'moveLimit'
                break
    return dict(pair=pair, side_a=side_a, opening=n, moves=moves, trace=trace, reason=reason,
                score=.5 if winner is None else int(winner == side_a))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--a', default='handcrafted')
    p.add_argument('--b', default='handcrafted')
    p.add_argument('--checkpoint')
    p.add_argument('--az-batch', type=int, default=1)
    p.add_argument('--az-sims', type=int, default=1000000)
    p.add_argument('--az-mate-nodes', type=int, default=0)
    p.add_argument('--az-probe-depth', type=int, default=0)
    p.add_argument('--az-probe-nodes', type=int, default=2000)
    p.add_argument('--opt-a', action='append', default=[])
    p.add_argument('--opt-b', action='append', default=[])
    p.add_argument('--pairs', type=int, default=8)
    p.add_argument('--ms', type=int, default=10)
    p.add_argument('--grace', type=int, default=10)
    p.add_argument('--qdepth', type=int, default=2)
    p.add_argument('--seed', type=int, default=80000)
    p.add_argument('--opening', type=int, default=10)
    p.add_argument('--all-openings', action='store_true')
    p.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
    a = p.parse_args()
    if min(a.pairs, a.ms) < 1 or not 0 <= a.opening < PLY_CAP or a.grace < 0 or not 0 <= a.qdepth <= 12:
        p.error('invalid match parameters')
    if not (1 <= a.az_batch <= 256 and 1 <= a.az_sims <= 1000000 and
            0 <= a.az_mate_nodes <= 100000000 and 0 <= a.az_probe_depth <= 64 and
            1 <= a.az_probe_nodes <= 100000000):
        p.error('invalid AZ parameters')
    if ('az' in (a.a, a.b)) != bool(a.checkpoint):
        p.error('AZ requires a frozen --checkpoint')
    os.sched_setaffinity(0, [a.cpu])
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[k] = '1'
    files = [__file__, './chushogi-gen', './chushogi-ab']
    if a.checkpoint:
        files += ['./chushogi-az', a.checkpoint, 'az/eval_server.py', 'az/model.py']
    files += [f for f in (a.a, a.b) if f not in ('handcrafted','az')]
    config = {**vars(a), 'out':str(a.out), 'files':{str(Path(f)):sha(f) for f in files},
              'source_digest':source_digest(), 'revision':revision(), 'rules':'lishogi', 'occurrences':4, 'cap':PLY_CAP,
              'cpu_model':next(line.split(':')[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                               if line.startswith('model name')), 'os':platform.platform(),
              'gpu':'none', 'memory':'OS available, no engine-specific limit', 'threads':1,
              'python':platform.python_version()}
    if a.checkpoint:
        import torch
        config['torch'] = str(torch.__version__)
        config['az_eval'] = 'frozen cpu fp32, single inference thread, no cross-game batching'
    manifest(a.out, config)
    records = []
    with eval_server(a.checkpoint, a.out) as port, ExitStack() as stack:
        if port is not None:
            # Pay lazy framework/model initialization before starting a clock.
            warm = USI('./chushogi-az')
            try:
                warm.send('usi')
                warm.read('usiok', time.monotonic()+10)
                for name, value in dict(EvalPort=port, Sims=2, Batch=1, MateNodes=0,
                                        ProbeDepth=0, Seed=1, OpeningSamplingPlies=0).items():
                    warm.send(f'setoption name {name} value {value}')
                warm.ready()
                warm.send('usinewgame')
                warm.send('position startpos')
                warm.send('go nodes 2')
                warm.read('bestmove', time.monotonic()+30)
            finally:
                warm.close()
        ref = Player('./chushogi-gen', '')
        stack.callback(ref.close)
        ref.cmd('rules lishogi', 'ok')
        for pair in range(a.pairs):
            for color in (0, 1):
                path = a.out / f'game-{pair:04d}-{color}.json'
                if not path.exists():
                    save(path, game(a, ref, pair, color, port))
                records.append(json.loads(path.read_text()))
    scores = [r['score'] for r in records]
    mean = sum(scores)/len(scores)
    # Distribution-free two-sided fixed-sample Hoeffding interval on independent
    # [0,1] opening-pair means, including degenerate all-draw pilots.
    radius = math.sqrt(math.log(40)/(2*a.pairs))
    report = dict(wins=scores.count(1), draws=scores.count(.5), losses=scores.count(0),
                  score=mean, games=len(scores), pairs=a.pairs, interval95=[max(0,mean-radius), min(1,mean+radius)],
                  reasons=dict(Counter(r['reason'] for r in records)))
    save(a.out / 'summary.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
