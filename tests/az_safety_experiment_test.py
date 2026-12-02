import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'az'))
import safety_experiment as S


def record(enabled):
    return dict(selfplay=dict(safe_sampling=enabled,safe_policy=enabled),
                moves=['a','b'],samples=[dict(ply=0),dict(ply=4)])


class SafetyExperimentTest(unittest.TestCase):
    def test_forks_preserve_state_and_differ_only_in_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);source=p/'source';(source/'ckpt').mkdir(parents=True)
            (source/'ckpt/iter_0422.pt').write_bytes(b'network-and-both-optimizer-states')
            (source/'loop_config.json').write_text(json.dumps(dict(python=sys.executable,
                root_policy_temp=1.25,optimizer='muon_adamw',train_steps=200,seed=1)))
            d=source/'games/iter_000422';d.mkdir(parents=True);(d/'game_0.json').write_text('{}')
            binary=p/'engine';binary.write_bytes(b'frozen-engine')
            m=S.prepare_branches(source,422,p/'experiment',binary)
            a,b=m['branches']
            self.assertEqual({k for k in a['settings'] if a['settings'][k]!=b['settings'][k]},
                             {'safe_sampling','safe_policy'})
            for branch in (a,b):
                run=Path(branch['run_dir'])
                self.assertEqual((run/'ckpt/current.pt').read_bytes(),b'network-and-both-optimizer-states')
                self.assertIn('--optimizer',branch['command'])
                self.assertEqual(branch['command'][branch['command'].index('--optimizer')+1],'muon_adamw')
                self.assertEqual((run/'games/iter_000422/game_0.json').stat().st_mtime_ns,
                                 (d/'game_0.json').stat().st_mtime_ns)
            self.assertNotIn('--safe-policy',a['command']);self.assertIn('--safe-policy',b['command'])
            cmd=S.evaluation_command(p,m,dict(python=sys.executable,pairs=200,opening_seed=123))
            self.assertIn('--proof-aware',cmd);self.assertIn('--royal-filter',cmd)
            self.assertNotIn('--safe-sampling',cmd)
            self.assertEqual(cmd[cmd.index('--pairs')+1],'200')

    def test_paired_analysis_rejects_missing_colors_and_preserves_pairs(self):
        rows=[dict(earlier='a',later='b',pair=i,color=c,score=float(i%2))
              for i in range(4) for c in (0,1)]
        result=S.paired_report(rows,'a','b',4,17)
        self.assertEqual(result['score'],.5)
        self.assertEqual(result['paired_bootstrap_95_interval'],[0.,1.])
        self.assertEqual(result['evidence'],'inconclusive')
        with self.assertRaisesRegex(ValueError,'paired openings'):
            S.paired_report(rows[:-1],'a','b',4,17)
        with self.assertRaisesRegex(ValueError,'ordering'):
            S.paired_report(rows,'b','a',4,17)

    def test_managed_continuation_accepts_a_manifest_without_a_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);(out/'manifest.json').write_text('{}')
            with patch.object(S.shutil,'which',return_value='/fake/supervisord'), \
                 patch.object(S.subprocess,'run') as run:
                S.launch_managed(out,['python','/frozen/continue_training.py','--supervise'],
                                 program='selfplay-training')
            config=(out/'supervisor.conf').read_text()
            self.assertIn('[program:selfplay-training]',config)
            self.assertIn('command=python /frozen/continue_training.py --supervise',config)
            self.assertIn('autorestart=false',config)
            run.assert_called_once()

    def test_record_validation_rejects_wrong_flags_or_missing_games(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);d=run/'games/iter_000423';d.mkdir(parents=True)
            for i in range(88):(d/f'game_{i}.json').write_text(json.dumps(record(True)))
            r=S.validate_training(run,422,1,True)
            self.assertEqual((r['games'],r['positions'],r['trainable_positions']),(88,176,88))
            with self.assertRaisesRegex(RuntimeError,'metadata'):S.validate_training(run,422,1,False)
            (d/'game_0.json').unlink()
            with self.assertRaisesRegex(RuntimeError,'expected 88'):S.validate_training(run,422,1,True)

    def test_audit_replays_new_games_and_excludes_inherited_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);branches=[]
            for name in ('baseline','safety'):
                run=p/name;old=run/'games/iter_000422';old.mkdir(parents=True)
                (old/'game_old.json').write_text('inherited replay must not be opened')
                new=run/'games/iter_000423';new.mkdir()
                rec=dict(initial='4gtkt4/4se1h3f/f9m1/1c8o1/12/10s1/12/12/10+c1/2S5K3/12/2C5+r3 b - 319',
                         moves=['4j5i'],samples=[dict(ply=0,policy=[])])
                (new/'game_0.json').write_text(json.dumps(rec))
                branches.append(dict(name=name,run_dir=str(run)))
            manifest=dict(source_iteration=422,pilot_iterations=1,branches=branches)
            engine=Path(__file__).resolve().parents[1]/'chushogi-az'
            r=S.audit_branches(manifest,p/'audit',engine,1,17)
            for name in ('baseline','safety'):
                self.assertEqual(r['summary'][name]['positions'],1)
                self.assertEqual(r['summary'][name]['counts']['played_hanging_with_alternative'],1)

    def test_supervisor_runs_two_branches_then_safe_evaluation_and_report(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);source=out/'source_run';(source/'ckpt').mkdir(parents=True)
            cp=source/'ckpt/iter_0422.pt';cp.write_bytes(b'original')
            protocol=dict(source=str(source),iteration=422,iterations=1,start_step=84600,
                end_step=84800,start_muon_updates=44000,checkpoint_sha256=S.sha256(cp),
                order_seed=20261111,opening_seed=99,audit_seed=3,audit_positions=5,
                python=sys.executable,pairs=2)
            S.save(out/'protocol.json',protocol)
            branches=[dict(name=n,run_dir=str(out/n),command=[n]) for n in ('baseline','safety')]
            for b in branches:(Path(b['run_dir'])/'ckpt').mkdir(parents=True)
            manifest=dict(source_iteration=422,pilot_iterations=1,branches=branches)
            calls=[]
            class Process:
                pid=99999
                def __init__(self,cmd,**kw):
                    calls.append(cmd)
                    if cmd[0] in ('baseline','safety'):
                        run=out/cmd[0];d=run/'games/iter_000423';d.mkdir(parents=True)
                        for i in range(88):(d/f'game_{i}.json').write_text(json.dumps(record(cmd[0]=='safety')))
                        torch.save(dict(step=84800,optimizer=dict(kind='muon_adamw',muon_updates=44200)),run/'ckpt/iter_0423.pt')
                        (run/'loop.log').write_text('[loop] finished\n')
                    else:
                        d=out/'final_strength';d.mkdir()
                        for pair in range(2):
                            for color in (0,1):
                                S.save(d/f'game_{pair}_{color}.json',dict(pair=pair,color=color,score=1.,
                                    earlier=str(out/'baseline/ckpt/iter_0423.pt'),later=str(out/'safety/ckpt/iter_0423.pt')))
                def wait(self):return 0
                def poll(self):return 0
            with patch.object(S,'running_workloads',return_value=[]), \
                 patch.object(S,'prepare_branches',return_value=manifest), \
                 patch.object(S.subprocess,'Popen',Process), \
                 patch.object(S.signal,'signal'), \
                 patch.object(S,'audit_branches',return_value={'summary':{}}):
                S.supervise(out)
            state=json.loads((out/'status.json').read_text());report=json.loads((out/'report.json').read_text())
            self.assertEqual(state['status'],'complete')
            self.assertEqual([c[0] for c in calls[:2]],['baseline','safety'])
            self.assertIn('--proof-aware',calls[2]);self.assertIn('--royal-filter',calls[2])
            self.assertEqual(report['strength']['score'],1.)
            self.assertEqual(report['strength']['evidence'],'safety_favored')
            self.assertEqual(cp.read_bytes(),b'original')


if __name__=='__main__':unittest.main()
