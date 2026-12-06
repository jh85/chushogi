"""Independently tally the transfer experiment from frozen games, labels and integer scores."""
from collections import defaultdict
from contextlib import closing
from math import isclose
from statistics import mean
import sys

import numpy as np
import supervision_transfer642 as exp
from common import save, sha


def interval(values):
    observations = np.asarray(values,dtype=float)
    rng = np.random.default_rng(exp.BOOT)
    draws = rng.integers(len(values),size=(50000,len(values)))
    return np.quantile(observations[draws].mean(axis=1),[.025,.975]).tolist()


def audit_openings():
    historical = {}
    for dataset in (exp.BROAD,exp.EARLIER,exp.ROLLOUT):
        for row in exp.study.read_archive(dataset):
            seed = row['seed']
            if seed in historical:
                continue
            if dataset==exp.BROAD:
                trajectory = exp.prev.ROOT/'research/runs/sibling-train642/trajectories/games'/f'{seed}.json'
                moves = exp.prev.load(trajectory)['moves']
            else:
                moves = row['moves']
            if len(moves)<10:
                raise ValueError('incomplete old opening')
            historical[seed] = moves[:10]
    fresh = [r for suite in exp.prev.load(exp.OUT/'config.json')['suites'].values() for r in suite]
    with closing(exp.prev.Player(str(exp.prev.SNAP/'chushogi-gen'),'')) as referee:
        referee.cmd('rules lishogi','ok')
        def board(moves):
            referee.cmd('position sfen '+exp.prev.INITIAL+' moves '+' '.join(moves),'ok')
            return exp.sibling.input_key(referee.cmd('sfen','sfen'))
        old_keys = {board(moves) for moves in historical.values()}
        new_keys = {board(r['moves']) for r in fresh}
    assert len(new_keys)==len(fresh) and not old_keys & new_keys
    assert not historical.keys() & {r['seed'] for r in fresh}
    return dict(historical_games=len(historical),distinct_historical_ten_ply_inputs=len(old_keys),
                new_source_and_reserved_openings=len(fresh),shared_ten_ply_inputs=0)


def audit():
    opening_result = audit_openings()
    report = exp.prev.load(exp.OUT/'offline.json')
    cases = exp.study.read_archive(exp.OUT/'test-plan.json.gz')
    labels = exp.study.read_archive(exp.OUT/'test-labels.json.gz')
    scores = exp.study.read_archive(exp.OUT/'test-choices.json.gz')
    by_game = defaultdict(list)
    for row,graded,scored in zip(cases,labels,scores,strict=True):
        assert row['id']==graded['id']==scored['id']
        assert [(c['move'],c['sfen']) for c in row['children']]==[(c['move'],c['sfen']) for c in graded['children']]
        points = [c['labels']['1024']['points'] for c in graded['children']]
        assert points==scored['points']
        def credit(arm,seed):
            left,right = scored['cp'][f'{arm}-{seed}']['two_plies']
            if left==right:
                return mean(points)
            return points[int(right>left)]
        by_game[row['seed']].append(mean(credit('search',s)-credit('rollout',s) for s in exp.FIT_SEEDS))
    game_gains = [mean(v) for v in by_game.values()]
    gain = mean(game_gains)
    assert isclose(gain,report['modes']['two_plies']['improvement'],abs_tol=1e-14)
    assert np.allclose(interval(game_gains),report['modes']['two_plies']['paired95'],atol=1e-14,rtol=0)
    assert (gain>0)==report['match_gate']
    summary = dict(openings=opening_result,positions=len(cases),games=len(by_game),recomputed_gain=gain,
        games_favor_search=sum(x>0 for x in game_gains),games_favor_rollout=sum(x<0 for x in game_gains),
        tied_games=game_gains.count(0),offline=sha(exp.OUT/'offline.json'))
    if gain>0:
        archive = exp.OUT/'match-games.json.gz'
        rows = exp.study.read_archive(archive)['250']['games']
        published = exp.prev.load(exp.OUT/'match-summary.json')
        openings = exp.prev.load(exp.OUT/'config.json')['suites']['match']
        points = []
        for i,opening in enumerate(openings):
            pair = rows[2*i:2*i+2]
            assert [g['side_a'] for g in pair]==[0,1] and all(g['moves'][:10]==opening['moves'] for g in pair)
            points.extend(g['score'] for g in pair)
        assert len(points)==192 and (points.count(1),points.count(.5),points.count(0))==tuple(
            published[k] for k in ('wins','draws','losses'))
        assert mean(points)==published['score'] and sha(archive)==published['archive']
        pair_scores = [mean(p) for p in zip(points[::2],points[1::2],strict=True)]
        paired95 = interval(pair_scores)
        assert paired95==published['paired95']
        summary['verified_match_games'] = len(points)
        summary['recomputed_match_paired95'] = paired95
    save(exp.OUT/'audit.json',summary)
    print(summary)


if __name__=='__main__':
    if sys.argv[1:]==['--openings']:
        print(audit_openings())
    elif not sys.argv[1:]:
        audit()
    else:
        raise SystemExit('use --openings or no arguments')
