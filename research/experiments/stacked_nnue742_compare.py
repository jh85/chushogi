"""Compare 1,024- and 2,048-wide stacks on shared game-disjoint labels."""
import json
from pathlib import Path

import numpy as np

import stacked_nnue742 as exp
from common import save, sha


SEEDS = (1234200, 1234201, 1234202)
WIDE_SEEDS = (1234210, 1234211, 1234212)
CONTROL = exp.OUT / '32x32-u3648'
CANDIDATE = exp.OUT / 'ft2048-32x32-u3648'
OUT = exp.OUT / 'ft2048-vs-ft1024.json'
BOOTSTRAPS = 20000


def read_games(path):
    data = json.loads(path.read_text())['development']
    return {int(k): np.asarray(v, dtype=np.float64) for k, v in data.items()}


def main():
    arms = {}
    ids = None
    for name, seeds, folder in (('ft1024', SEEDS, CONTROL), ('ft2048', WIDE_SEEDS, CANDIDATE)):
        models = []
        for seed in seeds:
            path = folder / f'{seed}.json'
            if not path.exists():
                raise FileNotFoundError(path)
            record = json.loads(path.read_text())
            games = read_games(path)
            keys = tuple(sorted(games))
            if ids is None:
                ids = keys
            elif keys != ids:
                raise ValueError(f'{name} validation games do not align')
            models.append(np.stack([games[k] for k in ids]))
        arms[name] = np.stack(models)
    a, b = arms['ft1024'], arms['ft2048']  # seed × game × [wins,pairs,error,children]
    if not np.array_equal(a[:, :, (1, 3)], b[:, :, (1, 3)]):
        raise ValueError('validation denominators differ')

    def summary(x):
        seed_rates = []
        for model in x:
            summed = model.sum(0)
            seed_rates.append(dict(ordering_pct=100*summed[0]/summed[1],
                                   value_mae_pp=100*summed[2]/summed[3]))
        return dict(ordering_pct=float(np.mean([v['ordering_pct'] for v in seed_rates])),
                    value_mae_pp=float(np.mean([v['value_mae_pp'] for v in seed_rates])),
                    by_seed=seed_rates)

    rng = np.random.default_rng(2048_1024)
    boot = np.empty((BOOTSTRAPS, 2))
    # Resample whole source games and the independent training seeds separately.
    for i in range(BOOTSTRAPS):
        game_ix = rng.integers(0, len(ids), len(ids))
        rates = []
        for x in (a, b):
            model_ix = rng.integers(0, x.shape[0], x.shape[0])
            by_seed = []
            for m in model_ix:
                sums = x[m, game_ix].sum(0)
                by_seed.append((100*sums[0]/sums[1], 100*sums[2]/sums[3]))
            rates.append(np.mean(by_seed, axis=0))
        boot[i] = rates[1] - rates[0]
    point_a, point_b = summary(a), summary(b)
    report = dict(driver=sha(__file__), development=sha(exp.data.OUT/'development.json.gz'),
                  protocol='three seeds per width; game-disjoint shared 742 development split; whole-game plus training-seed bootstrap',
                  source_games=len(ids), seeds_1024=list(SEEDS), seeds_2048=list(WIDE_SEEDS),
                  updates=3648, bootstrap_seed=2048_1024, bootstrap_replicates=BOOTSTRAPS,
                  networks={str(s): sha(CONTROL/f'{s}/candidate.nnue') if (CONTROL/f'{s}/candidate.nnue').exists()
                            else sha(exp.data.RUN/f'fit/full/{s}/step-3648.nnue') for s in SEEDS},
                  candidate_networks={str(s): sha(exp.RUN/f'ft2048-32x32-u3648/{s}/candidate.nnue') for s in WIDE_SEEDS},
                  results={'ft1024': point_a, 'ft2048': point_b},
                  delta_2048_minus_1024=dict(ordering_pp=point_b['ordering_pct']-point_a['ordering_pct'],
                       ordering_bootstrap95_pp=np.quantile(boot[:, 0], [.025, .975]).tolist(),
                       value_mae_pp=point_b['value_mae_pp']-point_a['value_mae_pp'],
                       value_mae_bootstrap95_pp=np.quantile(boot[:, 1], [.025, .975]).tolist()))
    save(OUT, report)
    print(json.dumps(report['delta_2048_minus_1024'], indent=2))


if __name__ == '__main__':
    main()
