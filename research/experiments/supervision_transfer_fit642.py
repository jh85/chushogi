"""Fit matched students, measure fresh decision costs and apply the playing-match gate."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import fcntl
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import supervision_transfer642 as exp
import strong_continuations_data642 as grader
from common import manifest, save, sha

OUT, RUN = exp.OUT, exp.RUN
SNAP = exp.prev.SNAP
MODELS = OUT/'models'
PRIOR = SNAP/'prior-signed.nnue'
ARMS = ('rollout','search')


def model(arm, seed):
    return MODELS/f'{arm}-{seed}.nnue'


def models():
    return {'incumbent':PRIOR, **{f'{arm}-{seed}':model(arm,seed) for seed in exp.FIT_SEEDS for arm in ARMS}}


def verify_inputs():
    cfg = exp.prev.load(OUT/'config.json')
    frozen = exp.prev.load(OUT/'freeze/config.json')
    assert frozen['protocol']==sha(OUT/'config.json') and frozen['plan']==sha(OUT/'test-plan.json.gz')
    assert cfg['design']==sha(exp.DESIGN) and cfg['driver']==sha(exp.__file__)
    assert cfg['source_driver']==sha(exp.prev.__file__) and frozen['sources']==sha(OUT/'source-games.json.gz')
    for path, expected in cfg['training_files'].items():
        if sha(exp.prev.ROOT/path)!=expected:
            raise ValueError('changed training file '+path)
    for name, expected in cfg['files'].items():
        if sha(SNAP/name)!=expected:
            raise ValueError('changed snapshot file '+name)
    return cfg


def fit(cfg):
    import torch
    import disagreement_rollouts_fit642 as old
    trial = old.trial
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    os.chdir(trial.BUILD)
    broad = exp.study.read_archive(exp.BROAD)
    original = [r for r in broad+exp.study.read_archive(exp.EARLIER) if r['split']=='train']
    validation = [r for r in broad if r['split']=='validation']
    roll = {exp.study.ident(r):r for r in exp.study.read_archive(exp.ROLLOUT) if r['split']=='train'}
    deep = exp.study.read_archive(exp.DEEP)
    if len(original)!=1766 or len(validation)!=410 or len(deep)!=48 or set(roll)!={r['id'] for r in deep}:
        raise ValueError('training population changed')
    original_x, original_y, original_mask, _ = trial.prepare(original)
    x0 = original_x['control']
    with np.load(exp.TENSORS,allow_pickle=False) as archived:
        if archived['root_ids'].tolist()!=[r['id'] for r in deep]:
            raise ValueError('training tensors out of order')
        x, deep_y, mask = (torch.from_numpy(archived[k]) for k in ('ids','targets','mask'))
    rollout_y = torch.zeros_like(deep_y)
    rank_roots = []
    for i,row in enumerate(deep):
        a = roll[row['id']]
        assert a['sfen']==row['sfen'] and a['moves']==row['moves']
        rankable = row['rank_preferred_child'] is not None
        for j,(before,c) in enumerate(zip(a['children'],row['children'],strict=True)):
            assert (before['sfen'],before['move'])==(c['sfen'],c['move'])
            active_ids = x[i,j][x[i,j]!=0].tolist()
            assert active_ids==trial.fit.features(c['sfen']) and bool(mask[i,j])==c['use_value']
            if mask[i,j]:
                assert np.isclose(c['value_target'],deep_y[i,j,1].item())
                target = (sum(before['mover_points_by_ab_side'])+.5)/3
                assert before['train_target']==target
                rollout_y[i,j,1] = target
                if rankable:
                    rollout_y[i,j,0] = target
        if rankable:
            rank_roots.append(i)
    assert mask.sum()==94 and not mask[:,2].any() and len(rank_roots)==17
    weights = {}
    for arm,y in zip(ARMS,(rollout_y,deep_y)):
        low,high = (y[:,0]-y[:,1]).unbind(-1)
        w = (mask[:,0]&mask[:,1])*(low.abs()/.01).clamp(max=1)*torch.where(low*high>0,1.,.25)*(high!=0)
        used = torch.where(w>0)[0].tolist()
        assert set(used)<=set(rank_roots) and all(abs(w[j].item()-1)<1e-5 for j in used)
        weights[arm] = len(used)
    length = max(x0.shape[-1], x.shape[-1])
    ids = torch.cat([torch.nn.functional.pad(t,(0,length-t.shape[-1])) for t in (x0,x)])
    active = torch.cat((original_mask,mask))
    targets = {arm:torch.cat((original_y,y)) for arm,y in zip(ARMS,(rollout_y,deep_y))}
    temp = exp.prev.load(old.prior.exp.OUT/'results.json')['temperature']['new_control']
    initial = trial.screen.base.read_net(trial.task.pilot.NET,16)
    source_paths = [trial.__file__,trial.screen.__file__,trial.screen.base.__file__,trial.fit.__file__]
    manifest(MODELS,dict(frozen=sha(OUT/'freeze/config.json'),driver=sha(__file__),
        seeds=cfg['fit_seeds'], base_roots=len(original), extra_roots=len(deep), extra_children=int(mask.sum()),
        rank_eligible=len(rank_roots), rank_nonzero=weights, temperature_cp=temp, residual_cap_cp=100*trial.screen.BUDGET/128,
        epochs=trial.fit.EPOCHS, batch=trial.fit.BATCH, lr=trial.fit.LR, ranking_weight=trial.fit.PAIR_WEIGHT,
        initialization=sha(trial.task.pilot.NET),trainer={Path(p).name:sha(p) for p in source_paths},
        torch=str(torch.__version__), numpy=np.__version__, cpu=exp.CORES[0]))
    check = validation+old.adapt([roll[r['id']] for r in deep])
    verify_ids = trial.prepare(check)[0]['control']
    for seed in cfg['fit_seeds']:
        for arm in ('base',*ARMS):
            path = model(arm,seed)
            receipt = path.with_suffix('.json')
            if not receipt.exists():
                data = (x0,original_y,original_mask) if arm=='base' else (ids,targets[arm],active)
                t = time.monotonic()
                table, head = trial.train_model(path,data,initial,'control',seed,temp)
                secs = time.monotonic()-t
                trial.screen.verify_and_score(path,check,verify_ids,table,head,temp)
                save(receipt,dict(sha256=sha(path),train_seconds=secs,integer_parity_positions=3*len(check)))
            if sha(path)!=exp.prev.load(receipt)['sha256']:
                raise ValueError('changed fit '+str(path))
            if arm=='base' and sha(path)!=sha(old.prior.exp.OUT/'models'/f'new_control-{seed}.nnue'):
                raise ValueError('historical control did not reproduce')
    assert sha(model('base',exp.FIT_SEEDS[0]))==sha(PRIOR)
    print('Completed six matched fits and reproduced three original controls.',flush=True)


def init_grade(queue):
    grader.RUN = RUN
    grader.BUDGETS = (1024,)
    grader.start_worker(queue)


def grade_one(row):
    grader.RUN = RUN
    grader.grade(row)


def grade(rows):
    (RUN/'scores').mkdir(exist_ok=True)
    manifest(OUT/'grading',dict(plan=sha(OUT/'test-plan.json.gz'),fit=sha(MODELS/'config.json'),
        model_hashes={k:sha(p) for k,p in models().items()}, teacher=sha(SNAP/'teacher.pt'),
        budgets=[1024], teacher_cmd=grader.pilot.TEACHER_SEARCH.replace('--sims 64','--sims 1024'),
        teacher_driver=sha(grader.pilot.__file__), grading_driver=sha(grader.__file__),seed=642))
    exp.parallel(init_grade,grade_one,[r for r in rows if not (RUN/'scores'/(r['id']+'.json')).exists()])
    results = []
    for row in rows:
        data = exp.prev.load(RUN/'scores'/(row['id']+'.json'))
        assert data['id']==row['id']
        for c,t in zip(row['children'],data['children'],strict=True):
            assert (c['move'],c['sfen'])==(t['move'],t['sfen'])
            label = t['labels']['1024']
            assert 0<=label['points']<=1
            if label['source']=='search':
                assert label['search']['visits']==1024 and label['points']==grader.pilot.mover_points(label['search']['root_score'])
        results.append(data)
    exp.study.archive(OUT/'test-labels.json.gz',results)
    return results


def choices(rows, labels):
    from move_ranking import ab_player, static, search
    os.chdir(SNAP)
    records = []
    with ExitStack() as stack:
        engines = {}
        for name,path in models().items():
            engine = ab_player(stack,str(path))
            for option in exp.prev.OPTIONS:
                key,value = option.split('=')
                engine.send(f'setoption name {key} value {value}')
            engine.ready()
            engines[name] = engine
        for row,graded in zip(rows,labels,strict=True):
            assert row['id']==graded['id']
            points = [c['labels']['1024']['points'] for c in graded['children']]
            stats = {}
            for name,engine in engines.items():
                pairs = []
                for child,target in zip(row['children'],graded['children'],strict=True):
                    label = target['labels']['1024']
                    if label['source']=='board_or_history':
                        cp = int(30000*(2*label['points']-1))
                        pairs.append((cp,cp))
                        continue
                    cp = -static(engine,child['sfen'])
                    engine.send('usinewgame')
                    engine.send('position startpos moves '+' '.join([*row['moves'],child['move']]))
                    val,_ = search(engine,2)
                    pairs.append((cp,-val))
                stats[name] = {k:list(v) for k,v in zip(('static','two_plies'),zip(*pairs))}
            records.append(dict(id=row['id'],seed=row['seed'],window=row['window'],ply=row['ply'],points=points,cp=stats))
    exp.study.archive(OUT/'test-choices.json.gz',records)
    return records


def bootstrap(values):
    rng = np.random.default_rng(exp.BOOT)
    a = np.asarray(values,dtype=float)
    dist = np.concatenate([rng.choice(a,(1000,len(a))).mean(axis=1) for _ in range(50)])
    return np.quantile(dist,[.025,.975]).tolist()


def summarize(records,labels):
    modes = {}
    names = list(models())
    for mode in ('static','two_plies'):
        games = defaultdict(list)
        differing = Counter()
        for row in records:
            points = np.array(row['points'])
            picked = []
            for name in names:
                scores = np.array(row['cp'][name][mode])
                picked.append(np.sign(scores[1]-scores[0]))
            credit = [points[1] if p>0 else points[0] if p<0 else np.mean(points) for p in picked]
            games[row['seed']].append(points.max()-np.array(credit))
            for i,seed in enumerate(exp.FIT_SEEDS):
                differing[str(seed)] += int(picked[1+2*i]!=picked[2+2*i])
        cost = np.asarray([np.mean(rs,axis=0) for rs in games.values()])
        roll,deep = cost[:,1::2],cost[:,2::2]
        gains = roll-deep
        effect = gains.mean(axis=1)
        modes[mode] = dict(regret_by_model=dict(zip(names,cost.mean(axis=0).tolist())),
            regret={arm:float(a.mean()) for arm,a in zip(ARMS,(roll,deep))},
            improvement=float(effect.mean()), paired95=bootstrap(effect),
            by_seed=dict(zip(map(str,exp.FIT_SEEDS),gains.mean(axis=0).tolist())),
            distinct_choices=dict(differing), search_gain_over_incumbent=float((cost[:,0]-deep.mean(axis=1)).mean()),
            per_game_gain={str(k):float(v) for k,v in zip(games,effect)})
    primary = modes['two_plies']
    report = dict(protocol=sha(OUT/'config.json'),freeze=sha(OUT/'freeze/config.json'),fit=sha(MODELS/'config.json'),
        models={k:sha(p) for k,p in models().items()},labels=sha(OUT/'test-labels.json.gz'),
        choices=sha(OUT/'test-choices.json.gz'),games=len({r['seed'] for r in records}),positions=len(records),
        modes=modes,match_gate=bool(primary['improvement']>0),candidate_seed=exp.FIT_SEEDS[0],
        grade_worker_hours=sum(r['worker_seconds'] for r in labels)/3600,
        teacher_sources=dict(Counter(c['labels']['1024']['source'] for r in labels for c in r['children'])))
    save(OUT/'offline.json',report)
    print(f"Offline gain {primary['improvement']:+.6f}, paired interval {primary['paired95']}, match gate {report['match_gate']}",flush=True)
    return report


def check_saved_offline(rows, labels):
    path = OUT/'offline.json'
    if not path.exists():
        return None
    report = exp.prev.load(path)
    expected = dict(protocol=sha(OUT/'config.json'),freeze=sha(OUT/'freeze/config.json'),
        fit=sha(MODELS/'config.json'),models={k:sha(p) for k,p in models().items()},
        labels=sha(OUT/'test-labels.json.gz'),choices=sha(OUT/'test-choices.json.gz'))
    if any(report[k]!=v for k,v in expected.items()):
        raise ValueError('previous test result differs from current inputs')
    records = exp.study.read_archive(OUT/'test-choices.json.gz')
    for record,row,graded in zip(records,rows,labels,strict=True):
        assert record['id']==row['id']==graded['id']
        assert record['points']==[c['labels']['1024']['points'] for c in graded['children']]
    recalculated = summarize(records,labels)
    if recalculated!=report:
        raise ValueError('stored offline decision did not reproduce')
    return report


def play_lane(core,candidate):
    folder = RUN/'match'/f'cpu{core:02d}'
    folder.mkdir(parents=True,exist_ok=True)
    n = 96//len(exp.CORES)
    args = [sys.executable,'research/match.py',folder,'--a',candidate,'--b',PRIOR.name,'--cpu',core,
            '--pairs',n,'--seed',exp.MATCH_FIRST+exp.CORES.index(core)*n,'--all-openings','--opening',10,
            '--ms',250,'--grace',40,'--qdepth',2]
    for side in ('--opt-a','--opt-b'):
        for option in exp.prev.OPTIONS:
            args.extend([side,option])
    with (folder/'worker.log').open('a') as log:
        subprocess.run(list(map(str,args)),cwd=SNAP,stdout=log,stderr=subprocess.STDOUT,check=True)


def match(cfg,offline):
    if not offline['match_gate']:
        return
    candidate = model('search',exp.FIT_SEEDS[0])
    manifest(OUT/'match',dict(gate=sha(OUT/'offline.json'),candidate=sha(candidate),incumbent=sha(PRIOR),
        openings=96,ms=250,early_stop=False,cores=list(exp.CORES),options=cfg['options']))
    with ThreadPoolExecutor(len(exp.CORES)) as pool:
        list(pool.map(lambda c:play_lane(c,candidate),exp.CORES))
    blocks,games = [],[]
    for i,core in enumerate(exp.CORES):
        folder = RUN/'match'/f'cpu{core:02d}'
        block = exp.prev.load(folder/'config.json')
        n = 96//len(exp.CORES)
        expected = dict(a=str(candidate),b=PRIOR.name,ms=250,grace=40,qdepth=2,rules='lishogi',occurrences=4,
            cap=1000,seed=exp.MATCH_FIRST+i*n,opening=10,all_openings=True,cpu=core,pairs=n,
            opt_a=cfg['options'],opt_b=cfg['options'],threads=1,gpu='none')
        assert all(block[k]==v for k,v in expected.items())
        for key,digest in block['files'].items():
            assert digest==(sha(candidate) if key==str(candidate) else cfg['files'][str((SNAP/key).relative_to(SNAP))])
        blocks.append(block)
        for j in range(n):
            pair = i*n+j
            opening = cfg['suites']['match'][pair]
            for side in (0,1):
                g = exp.prev.load(folder/f'game-{j:04d}-{side}.json')
                assert (g['opening'],g['moves'][:10],g['pair'],g['side_a'])==(10,opening['moves'],j,side)
                games.append(dict(g,pair=pair,cpu=core))
    scores = [g['score'] for g in games]
    paired = np.array(scores).reshape(-1,2).mean(axis=1)
    report = dict(games=len(games),pairs=len(paired),wins=scores.count(1),draws=scores.count(.5),
        losses=scores.count(0),score=statistics.mean(scores),paired95=bootstrap(paired),
        reasons=dict(Counter(g['reason'] for g in games)),by_side=[statistics.mean(scores[j::2]) for j in (0,1)],
        challenger=sha(candidate),incumbent=sha(PRIOR),pair_scores=paired.tolist())
    for first,name in ((True,'challenger'),(False,'incumbent')):
        moves=[m for g in games for idx,m in enumerate(g['trace'],g['opening']) if (idx%2==g['side_a'])==first]
        report[name+'_play']=dict(median_depth=statistics.median(m['depth'] for m in moves),
            median_nodes=statistics.median(m['nodes'] for m in moves),decision_hours=sum(m['us'] for m in moves)/3.6e9,
            guard_probes=sum(m['guardprobes'] for m in moves))
    pending = OUT/'pending-match.gz'
    exp.study.archive(pending,{'250':dict(config=dict(pairs=96,blocks=blocks),games=games,summary=report)})
    subprocess.run([sys.executable,'tests/ab_replay.py',pending],cwd=SNAP,check=True)
    dest = OUT/'match-games.json.gz'
    pending.replace(dest)
    save(OUT/'match-summary.json',dict(report,archive=sha(dest),gate=sha(OUT/'offline.json')))
    print('Paired match',report['wins'],report['draws'],report['losses'],report['paired95'],flush=True)


def main():
    cfg = verify_inputs()
    allowed = os.sched_getaffinity(0)
    os.sched_setaffinity(0,[exp.CORES[0]])
    try:
        fit(cfg)
    finally:
        os.sched_setaffinity(0,allowed)
    # All candidate hashes are frozen before grading any held-out positions.
    rows = exp.study.read_archive(OUT/'test-plan.json.gz')
    labels = grade(rows)
    os.sched_setaffinity(0,[exp.CORES[0]])
    try:
        offline = check_saved_offline(rows,labels)
        if offline is None:
            records = choices(rows,labels)
            offline = summarize(records,labels)
    finally:
        os.sched_setaffinity(0,allowed)
    match(cfg,offline)


if __name__ == '__main__':
    with (RUN/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
