"""Vary data, epochs and width on the signed match player's frozen labels."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/experiments'))
import lion_encounters_fit642 as prior
from common import save, sha

trial = prior.trial
screen = trial.screen
RESULTS = ROOT / 'research/results/guard-vs-az642'
SUBSET_SEED = 1504200
BOOT_SEED = 1514200


def half_games(rows):
    groups = defaultdict(set)
    for row in rows:
        groups[row.get('source', 'broad')].add(row['seed'])
    rng = np.random.default_rng(SUBSET_SEED)
    selected = set()
    for source in sorted(groups):
        seeds = rng.permutation(sorted(groups[source]))
        selected.update(seeds[:len(seeds) // 2])
    return [r for r in rows if r['seed'] in selected]


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    os.chdir(trial.BUILD)
    broad_path = trial.task.OUT / 'labels.json.gz'
    targeted_path = prior.exp.OUT / 'labels.json.gz'
    frozen = prior.exp.pilot.load(prior.MODELS / 'config.json')
    assert (sha(broad_path), sha(targeted_path)) == (frozen['broad'], frozen['labels'])
    broad = trial.task.read_archive(broad_path)
    full = [r for r in broad + trial.task.read_archive(targeted_path) if r['split'] == 'train']
    validation = [r for r in broad if r['split'] == 'validation']
    held = sorted({r['seed'] for r in validation})
    assert len(full) == 1766 and len(validation) == 410 and set(held).isdisjoint(r['seed'] for r in full)
    match = prior.exp.pilot.load(RESULTS / 'config.json')
    base = screen.base.read_net(trial.task.pilot.NET, 16)
    _, origin, export = screen.layout([])
    report = dict(driver=sha(__file__), trainer=sha(screen.__file__), prior=sha(trial.task.pilot.NET),
                  engine=sha('chushogi-ab'), rules='lishogi', seeds=list(screen.SEEDS),
                  subset_seed=SUBSET_SEED, bootstrap_seed=BOOT_SEED, bootstrap_resamples=10000,
                  labels=[sha(broad_path), sha(targeted_path)], match_model=match['files']['prior-signed.nnue'],
                  cap_cp=screen.BUDGET * 100 / 128, lr=screen.fit.LR, batch=screen.fit.BATCH,
                  validation_roots=len(validation), validation_games=len(held), splits={}, cells={})
    observations = {}
    with TemporaryDirectory() as scratch:
        for sample, train in [('half', half_games(full)), ('full', full)]:
            game_ids = sorted({r['seed'] for r in train})
            report['splits'][sample] = dict(roots=len(train), games=game_ids)
            x, targets, mask, _ = trial.prepare(train)
            data = x['control'], targets, mask
            score_rows = train + validation
            score_ids = trial.prepare(score_rows)[0]['control']
            temperature = screen.fit.calibrate(train)
            for width in (16, 64):
                for epochs in (16, 32):
                    key = f'{sample}-w{width}-e{epochs}'
                    scores = []
                    hashes = []
                    for seed in screen.SEEDS:
                        path = Path(scratch) / f'{key}-{seed}.nnue'
                        with patch.object(screen.fit, 'EPOCHS', epochs):
                            table, head = screen.train_export(path, data, base, origin, export, width, seed,
                                                            temperature, False)
                        model = sha(path)
                        if (sample, width, epochs) == ('full', 16, 16):
                            assert model == sha(prior.MODELS / f'new_control-{seed}.nnue')
                            if seed == match['training_seed']:
                                assert model == report['match_model']
                        hashes.append(model)
                        by_game = screen.verify_and_score(path, score_rows, score_ids, table, head, temperature)
                        scores.append([by_game[str(g)] for g in [*game_ids, *held]])
                    by_seed = np.asarray(scores)
                    training = by_seed[:, :len(game_ids)].sum(axis=1)
                    evaluation = by_seed[:, len(game_ids):]
                    totals = evaluation.sum(axis=1)
                    assert np.all(totals[:, 1] == 463) and np.all(totals[:, 3] == 1069)
                    observations[key] = evaluation.mean(axis=0)
                    report['cells'][key] = dict(train_order=(training[:, 0]/training[:, 1]).mean(),
                                                valid_order=(totals[:, 0]/totals[:, 1]).mean(),
                                                valid_order_by_seed=(totals[:, 0]/totals[:, 1]).tolist(),
                                                valid_mae=(totals[:, 2]/totals[:, 3]).mean(), models=hashes)
                    print(key, report['cells'][key]['valid_order'], flush=True)
    # Each row of a draw contains whole validation games. Average the matched fits before resampling.
    draw = np.random.default_rng(BOOT_SEED).integers(len(held), size=(10000, len(held)))
    report['ordering_contrasts'] = {}
    for name, a, b in [('width', 'full-w64-e16', 'full-w16-e16'),
                       ('epochs', 'full-w16-e32', 'full-w16-e16'),
                       ('data', 'full-w16-e16', 'half-w16-e16'),
                       ('data_similar_updates', 'full-w16-e16', 'half-w16-e32')]:
        left, right = observations[a], observations[b]
        assert np.array_equal(left[:, 1], right[:, 1])
        credit = left[:, 0] - right[:, 0]
        deltas = credit[draw].sum(axis=1) / left[:, 1][draw].sum(axis=1)
        report['ordering_contrasts'][name] = dict(left=a, right=b, difference=credit.sum()/left[:, 1].sum(),
                                                 paired95=np.quantile(deltas, [.025, .975]).tolist())
    save(RESULTS / 'learning-curve.json', report)


if __name__ == '__main__':
    main()
