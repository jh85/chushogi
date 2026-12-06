"""Measure label stability and headroom for the frozen material-prior NNUE."""
from collections import Counter
import gzip
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESEARCH))
from common import save, sha
from train import FEATURES, features

PILOT = RESEARCH / 'results/sibling-pilot642'
NETWORK = RESEARCH / 'results/material-prior642/candidate.nnue'
SEED = 642113
RESAMPLES = 10000
MIN_GAP = .01


def ordinary(child):
    return all(label['source'] == 'search' and not label['search']['proven_mate']
               and not label['search']['all_root_moves_lost'] for label in child['labels'].values())


def quantized_cp(total):
    return max(-24000, min(24000, int(100 * total / 32768)))


def score_range(child, table, head, residual):
    # Confirm the full export reproduces the pilot's C++ score before isolating channel zero.
    ids = np.array(features(child['sfen']))
    acc = (table[np.abs(ids)-1] * np.sign(ids)[:, None]).sum(axis=0)
    acc[0] = np.clip(acc[0], -32768, 32768)
    acc[1:] = np.clip(acc[1:], -256, 256)
    score = -quantized_cp(acc @ head)
    if score != child['incumbent_static_cp']:
        raise ValueError('score differs from C++')
    mover_material = -acc[0] * head[0]
    lower, upper = quantized_cp(mover_material - residual), quantized_cp(mover_material + residual)
    if not lower <= score <= upper:
        raise ValueError('incumbent score outside residual bound')
    return lower, upper


def describe(pairs):
    same = sum(p['direction'] > 0 for p in pairs)
    reverse = sum(p['direction'] < 0 for p in pairs)
    return dict(pairs=len(pairs), games=len({p['game'] for p in pairs}),
                roots=len({p['root'] for p in pairs}), same=same, reversed=reverse,
                tied=len(pairs)-same-reverse)


def rate_interval(pairs, games):
    # Resample complete source games, preserving all sibling and within-game correlations.
    same = Counter(p['game'] for p in pairs if p['direction'] > 0)
    total = Counter(p['game'] for p in pairs)
    same = np.array([same[g] for g in games])
    total = np.array([total[g] for g in games])
    draws = np.random.default_rng(SEED).integers(len(games), size=(RESAMPLES, len(games)))
    denominators = total[draws].sum(axis=1)
    valid = denominators > 0
    rates = same[draws].sum(axis=1)[valid] / denominators[valid]
    return np.quantile(rates, [.025, .975]).tolist()


def main():
    labels = PILOT / 'labels.json.gz'
    config = json.loads((PILOT / 'config.json').read_text())
    summary = json.loads((PILOT / 'summary.json').read_text())
    if sha(labels) != summary['labels_sha256'] or sha(NETWORK) != config['incumbent']:
        raise ValueError('unexpected labels or network')
    rows = json.loads(gzip.decompress(labels.read_bytes()))
    plan = json.loads((PILOT / 'roots/config.json').read_text())['positions']
    data = NETWORK.read_bytes()
    if data[:8] != b'CHUNN001':
        raise ValueError('expected signed 16-unit network')
    weights = np.frombuffer(data[8:], dtype='<i2').astype(np.int64).reshape(FEATURES + 1, 16)
    head = weights[-1]
    residual = 256 * np.abs(head[1:]).sum()
    pairs = []
    ordinary_children = 0
    for root, expected in zip(rows, plan, strict=True):
        children = root['children']
        if any(root[k] != v for k, v in expected.items()) or len({c['sfen'] for c in children}) != 3:
            raise ValueError('pilot row differs from frozen plan')
        for child in children:
            if set(child['labels']) != {'64', '256'}:
                raise ValueError('missing search budget')
            for budget, label in child['labels'].items():
                search = label['search']
                if label['source'] == 'search' and (search['visits'] != int(budget)
                        or abs(label['points'] + search['root_score'] - 1) > 1e-8):
                    raise ValueError('invalid ordinary search label')
        eligible = [c for c in children if ordinary(c)]
        ordinary_children += len(eligible)
        ranges = {c['move']: score_range(c, weights[:-1], head, residual) for c in eligible}
        for a, b in combinations(eligible, 2):
            if a['labels']['256']['points'] < b['labels']['256']['points']:
                a, b = b, a
            low, high = (a['labels'][k]['points']-b['labels'][k]['points'] for k in ('64', '256'))
            cp = a['incumbent_static_cp'] - b['incumbent_static_cp']
            pairs.append(dict(game=root['seed'], root=root['id'], phase=root['phase'],
                              screened=abs(low) >= MIN_GAP, direction=(low*high > 0)-(low*high < 0),
                              incumbent='same' if cp > 0 else 'reversed' if cp < 0 else 'tied',
                              could_rank=ranges[a['move']][1] > ranges[b['move']][0],
                              quiet=not any(c['captures'] or c['promotes'] for c in (a, b))))

    games = sorted({r['seed'] for r in rows})
    screened = [p for p in pairs if p['screened']]
    close = [p for p in pairs if not p['screened']]
    stable = [p for p in screened if p['direction'] > 0]
    missed = [p for p in stable if p['incumbent'] != 'same']
    possible = [p for p in missed if p['could_rank']]
    report = dict(labels_sha256=sha(labels), network_sha256=sha(NETWORK), analysis_sha256=sha(__file__),
                  min_gap_64_points=MIN_GAP, bootstrap_seed=SEED, game_bootstrap_samples=RESAMPLES,
                  roots=len(rows), games=len(games), ordinary_children=ordinary_children,
                  ordinary=describe(pairs), screened=describe(screened), close=describe(close),
                  screened_same_ci95=rate_interval(screened, games), close_same_ci95=rate_interval(close, games),
                  screened_phase={phase:describe([p for p in screened if p['phase'] == phase])
                                  for phase in ('early', 'middle', 'late')},
                  screened_quiet=describe([p for p in screened if p['quiet']]),
                  incumbent_among_stable=dict(Counter(p['incumbent'] for p in stable)),
                  correction_cap_cp=float(100 * residual / 32768),
                  missed_outside_bound=len(missed)-len(possible),
                  missed_within_bound=dict(pairs=len(possible), games=len({p['game'] for p in possible}),
                                           roots=len({p['root'] for p in possible})))
    save(PILOT / 'scale-check.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
