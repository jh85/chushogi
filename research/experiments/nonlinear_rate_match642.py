"""Apply the registered offline screen and run the paired match if it passes."""
import fcntl

import nonlinear_rate642 as trial
from common import manifest, sha

base, match = trial.base, trial.match


def main():
    fit_cfg = base.read(trial.OUT/'config.json')
    grading = base.read(trial.OUT/'grading.json')
    if fit_cfg != trial.protocol() or grading['protocol'] != sha(trial.OUT/'config.json'):
        raise ValueError('Wrong fit or grade')
    if not grading['advance_to_match']:
        print('Fixed epoch-32 endpoints did not pass the registered match screen.')
        return

    source, old_results = match.SNAP, match.RESULTS
    earlier = base.read(old_results/'config.json')
    if (sha(old_results/'config.json') != base.read(old_results/'summary.json')['protocol']
            or earlier['driver'] != sha(match.__file__)
            or earlier['scheduler'] != sha(match.earlier.base.__file__)):
        raise ValueError('Changed match harness')
    # The earlier archive writer names its challenger "nonlinear". Expose the
    # specific training rate on each arm and use unambiguous weight filenames.
    arms = {k: dict(earlier[k], model=name, mixer_rate=fit_cfg[key]) for k,name,key in
            [('challenger','nonlinear','mixer_lr'), ('control','original','control_lr')]}
    nets = {v['model']: {} for v in arms.values()}
    files = {}
    match.RUN, match.RESULTS, match.SNAP = trial.RUN, trial.OUT/'match', trial.RUN/'snapshot'
    with (trial.RUN/'match.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, expected in earlier['files'].items():
            if not name.endswith('.nnue'):
                files[name] = match.freeze_file(name, source/name)
                if files[name] != expected:
                    raise ValueError('Changed runtime file '+name)
        for seed in trial.SEEDS:
            s = str(seed)
            for arm, filename, path, expected in [
                ('nonlinear', 'slow-'+s+'.nnue', trial.RUN/(trial.tag(seed)+'.nnue'), grading['native_checks'][s]['network']),
                ('original', 'original-'+s+'.nnue', source/earlier['networks']['nonlinear'][s], fit_cfg['controls'][s]['network'])]:
                files[filename] = match.freeze_file(filename,path)
                if files[filename] != expected:
                    raise ValueError('Wrong epoch-32 weights')
                nets[arm][s] = filename
        cfg = dict(earlier, **arms, driver=sha(__file__), prior_match=sha(old_results/'config.json'),
                   fit=grading['protocol'], grading=sha(trial.OUT/'grading.json'), files=files, networks=nets,
                   engines={name:'chushogi-ab' for name in nets})
        manifest(match.RESULTS,cfg)
        scheduler = match.earlier.base
        scheduler.RUN, scheduler.OUT, scheduler.SNAP = trial.RUN/'match', match.RESULTS, match.SNAP
        scheduler.play(cfg)
        match.report(cfg)


if __name__ == '__main__':
    main()
