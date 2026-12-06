"""Exercise the worker thread, last-iteration fallback and history on the wire."""
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research'))
from match import USI, Player, INITIAL

ref = Player('./chushogi-gen', '')
engine = USI('./chushogi-ab')
try:
    for line in ['usi','isready']:
        engine.send(line)
        engine.read('usiok' if line=='usi' else 'readyok',time.monotonic()+5)
    # The optional proof filters an actual bad NNUE choice, on the USI path.
    engine.send('setoption name EvalFile value research/models/pilot.nnue')
    engine.send('setoption name QDepth value 0')
    for budget, expected in [(0,'8d7e'),(1,'8d7e'),(2000,'8d8e')]:
        engine.send(f'setoption name RootGuardNodes value {budget}')
        engine.send('position sfen l11/ac3+O6/mvsf8/p1t1k5+P1/1pp9/12/5+B6/11p/PPPP8/MV9M/AC2T1G3FA/LF1SGKE1SC1L w - 194')
        engine.send('go depth 1')
        answer,stats = engine.read('bestmove',time.monotonic()+2)
        assert answer.split()[1]==expected
        if budget==2000: assert stats['guardmoves']==['8d7e']
        if budget==1: assert stats['guardunknown']==1 and not stats['guardmoves']
    ref.cmd(f'position sfen {INITIAL}', 'ok')
    legal = set(ref.cmd('legal', 'legal').split())
    engine.send('usinewgame')
    engine.send('position startpos')
    engine.send('go id 1 infinite')
    engine.send('stop')
    answer, _ = engine.read('bestmove',time.monotonic()+1)
    assert answer.split()[1] in legal and answer.endswith(' id 1')
    engine.send('stop')
    engine.send('go id 2 movetime 10')
    answer, _ = engine.read('bestmove',time.monotonic()+1)
    assert answer.split()[1] in legal and answer.endswith(' id 2')
    move = answer.split()[1]
    ref.cmd('move '+move,'ok')
    engine.send('position startpos moves '+move)
    engine.send('go id 3 depth 1')
    answer, _ = engine.read('bestmove',time.monotonic()+5)
    assert answer.split()[1] in ref.cmd('legal','legal').split() and answer.endswith(' id 3')
    engine.send('position sfen k11/2n9/12/12/12/12/12/12/12/12/8N3/11K b - 1 moves ' +
                ' '.join(['4k4j4k','10b10c10b']*3))
    engine.send('go depth 1')
    assert engine.read('bestmove',time.monotonic()+2)[0]=='bestmove resign'
finally:
    engine.close()
    ref.close()
print('USI stop, clocks, id echo, position extension and fourfold draw passed')
