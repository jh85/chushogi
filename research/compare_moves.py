"""Compare every legal move in the checked-in corpus with a frozen reference binary."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'az'))
from eval_match import Player

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('reference')
a = p.parse_args()
with ExitStack() as stack:
    engines = []
    for binary in (a.reference, './chushogi-gen'):
        eng = Player(binary, '')
        stack.callback(eng.close)
        engines.append(eng)
    n = 0
    for line in Path('tests/chushogi_cases.tsv').read_text().splitlines():
        command = line.split('\t')[0]
        answers = []
        for eng in engines:
            eng.cmd(command, 'ok')
            answers.append(eng.cmd('legal', 'legal').split())
        if answers[0] != answers[1]:
            raise ValueError(command)
        n += 1
    print(n, 'exact ordered move lists matched')
