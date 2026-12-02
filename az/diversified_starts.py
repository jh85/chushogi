"""Validated, deterministic allocation of full-history self-play starts."""
import hashlib
import json
import math
from pathlib import Path
import random
import re

from eval_match import INITIAL

MOVE = re.compile(r'(?:[1-9]|1[0-2])[a-l](?:[1-9]|1[0-2])[a-l](?:(?:[1-9]|1[0-2])[a-l])?\+?')


def history_id(initial, moves):
    return hashlib.sha256((initial+' moves '+' '.join(moves)).encode()).hexdigest()


def load_bank(path):
    bank = json.loads(Path(path).read_text())['positions']
    if not bank:
        raise ValueError('Empty diversified-start bank')
    ids, positions = set(), set()
    for row in bank:
        moves = row['moves']
        if row['initial'] != INITIAL or not moves or len(moves) >= 1000:
            raise ValueError('Invalid initial position or history length')
        if any(not MOVE.fullmatch(m) for m in moves):
            raise ValueError('Malformed move in start history')
        if row['id'] != history_id(row['initial'], moves) or row['id'] in ids:
            raise ValueError('Invalid or duplicate history ID')
        key = ' '.join(row['sfen'].split()[:3])
        if key in positions:
            raise ValueError('Duplicate starting board')
        if not math.isfinite(row['score']) or not .4 <= row['score'] <= .6:
            raise ValueError('Start outside the declared balance window')
        ids.add(row['id']); positions.add(key)
    return bank


def assign_starts(bank, workers, games, iteration, first_iteration, seed, probability):
    """Use each allocated bank entry at most once; no replacement on resume."""
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('Start probability must be in [0,1]')
    if probability == 0:
        return {}
    offset = (iteration-first_iteration)*workers*games
    if offset < 0 or offset+workers*games > len(bank):
        raise ValueError('Start bank exhausted or incorrect first iteration')
    order = list(range(len(bank)))
    random.Random(seed).shuffle(order)
    rng = random.Random(seed+iteration*100003)
    return {(w,g): bank[order[offset+w*games+g]]
            for w in range(workers) for g in range(games)
            if probability == 1 or rng.random() < probability}
