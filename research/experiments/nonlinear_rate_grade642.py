"""Grade the frozen epoch-32 mixer learning-rate trial using native evaluations."""
import subprocess

import numpy as np
import torch

import nonlinear_rate642 as trial
from common import save, sha

base, match = trial.base, trial.match


@torch.inference_mode()
def pooled_loss(model, data, material, recipe):
    sums = np.zeros(4)
    for i in range(0, len(material), 32):
        ids, targets, active = (t[i:i+32] for t in data)
        if active.any():
            bce, rank, weight = base.objective(model(ids, material[i:i+32]), targets, active, recipe)
            sums += [bce.double().sum().item(), bce.numel(), rank.double().sum().item(), weight.double().sum().item()]
    return float(sums[0]/sums[1] + recipe['ranking_weight']*sums[2]/sums[3])


def paired_metrics(slow, control, cfg):
    # Average the three fixed fits within each game; keep every child of a sampled game together.
    keys = sorted(control[0], key=int)
    def matrix(groups):
        if any(set(g) != set(keys) for g in groups):
            raise ValueError('Unpaired development games')
        return np.array([[g[k] for k in keys] for g in groups])
    a, b = matrix(slow), matrix(control)
    denominators = a[:,:,[1,3]]
    if not np.array_equal(denominators, b[:,:,[1,3]]) or not np.all(denominators == denominators[:1]):
        raise ValueError('Unpaired comparisons')
    def absolute(x):
        total = x.sum(axis=-2)
        return 100 * total[...,[0,2]] / total[...,[1,3]]
    games_a, games_b = a.mean(0), b.mean(0)
    delta = 100*(games_a-games_b)[:,[0,2]]
    counts = games_a[:,[1,3]]
    if len(keys) != 204 or tuple(counts.sum(0)) != (463,1069):
        raise ValueError('Wrong development population')
    ix = np.random.default_rng(cfg['bootstrap_seed']).integers(len(keys), size=(cfg['bootstrap_samples'],len(keys)))
    interval = np.quantile(delta[ix].sum(1)/counts[ix].sum(1), [.025,.975], axis=0)
    values = {}
    for i, name in enumerate(('ordering_percent','mae_pp')):
        values[name] = dict(control=absolute(games_b)[i], slow=absolute(games_a)[i],
            slow_minus_control=delta[:,i].sum()/counts[:,i].sum(), paired95_pp=interval[:,i].tolist(),
            control_by_seed=absolute(b)[:,i].tolist(), slow_by_seed=absolute(a)[:,i].tolist())
    return values


def grade():
    cfg = base.read(trial.OUT/'config.json')
    protocol = sha(trial.OUT/'config.json')
    if cfg != trial.protocol():
        raise ValueError('Registered protocol changed')
    study, recipe, original, data, material, val, vmat, rows = base.fit.prepare()
    if study != base.read(base.fit.OUT/'fit/config.json'):
        raise ValueError('Changed input tensors')
    replay = base.read(trial.OUT/(trial.tag(trial.SEEDS[0], True)+'.json'))
    old_sat = base.read(base.OUT/'influence.json')['results']
    if (replay['protocol'] != protocol or replay['network'] != cfg['controls'][str(trial.SEEDS[0])]['network']
            or replay['network'] != sha(trial.RUN/(trial.tag(trial.SEEDS[0],True)+'.nnue'))
            or replay['curve']['32'] != old_sat[str(trial.SEEDS[0])]['float_gates_final']):
        raise ValueError('Equal-rate replay failed')
    eligible = val[2].numpy()
    control_groups, slow_groups, checks, responsive, losses = [], [], {}, [], {}
    for seed in trial.SEEDS:
        s = str(seed)
        label = trial.tag(seed)
        rec = base.read(trial.OUT/(label+'.json'))
        path = trial.RUN/(label+'.nnue')
        ckpath = trial.RUN/(label+'.pt')
        if (rec['protocol'] != protocol or rec['seed'] != seed or rec['epoch'] != base.EPOCH or rec['replay']
                or rec['network'] != sha(path) or rec['checkpoint'] != sha(ckpath)):
            raise ValueError('Wrong candidate endpoint')
        ck = torch.load(ckpath, map_location='cpu', weights_only=True)
        model = base.Mixer(original, seed)
        model.load_state_dict(ck['model'])
        if (set(map(int,rec['curve'])) != set(trial.OBSERVE)
                or rec['curve']['0'] != old_sat[s]['float_gates_initial']
                or trial.float_saturation(model,val) != rec['curve']['32']):
            raise ValueError('Inconsistent gate measurements')
        responsive.append(rec['curve']['32']['interior'] > old_sat[s]['float_gates_final']['interior'])
        native = match.natives(path,rows)
        ref, gates = base.integer_scores(path,val[0].numpy())
        if native.size != 1230 or not np.array_equal(ref,native):
            raise ValueError('Native score mismatch')
        slow_groups.append(base.audit.grade.static_metrics(rows,native,recipe['temperature_cp']))
        control = base.read(base.OUT/(base.train.name(base.WIDTH,seed)+'.json'))
        old_native = match.natives(match.SNAP/f'nonlinear-{seed}.nnue',rows)
        control_observations = base.audit.grade.static_metrics(rows,old_native,recipe['temperature_cp'])
        if control['by_game'] != control_observations:
            raise ValueError('Frozen teacher agreement differs')
        control_groups.append(control_observations)
        with torch.inference_mode():
            fp = torch.cat([model(val[0][i:i+32],vmat[i:i+32]) for i in range(0,len(vmat),32)]).numpy()
        checks[s] = dict(network=rec['network'], native_children=native.size,
            mean_abs_export_cp=float(np.abs(fp[eligible]-native[eligible]).mean()),
            integer_gate_interior_fraction=float((np.abs(gates[eligible])<256).mean()),
            native_suite=subprocess.check_output([match.SNAP/'ab-tests',path],cwd=match.SNAP,text=True).strip())
        losses[s] = dict(control=control['pooled'], slow={k:pooled_loss(model,d,m,recipe)
            for k,d,m in [('training',data,material),('validation',val,vmat)]})
    metrics = paired_metrics(slow_groups, control_groups, cfg)
    decision = all(responsive) and metrics['ordering_percent']['slow_minus_control'] >= cfg['ordering_screen_pp']
    counts_path = trial.OUT/'development-counts.json'
    save(counts_path, {str(s):dict(slow=a,control=b) for s,a,b in
                       zip(trial.SEEDS,slow_groups,control_groups,strict=True)})
    result = dict(protocol=protocol, grader=sha(__file__), controls=cfg['controls'], native_checks=checks,
        development_counts=sha(counts_path),
        ordinary_children=int(eligible.sum()), comparisons=463, games=204, pooled_loss_by_seed=losses,
        metrics=metrics, gate_interior_improved_by_seed=responsive, advance_to_match=bool(decision),
        equal_rate_replay=replay['network'],
        gates={str(s):dict(control=old_sat[str(s)]['float_gates_final'],
            slow=base.read(trial.OUT/(trial.tag(s)+'.json'))['curve']['32']) for s in trial.SEEDS})
    save(trial.OUT/'grading.json',result)
    print(metrics, 'advance to match', decision, flush=True)


if __name__ == '__main__':
    grade()
