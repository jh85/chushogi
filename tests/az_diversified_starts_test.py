import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'az'))
from diversified_starts import assign_starts, history_id, load_bank
from diversification_experiment import acceptable, prepare_branches, evaluation_command, validate_branch
from eval_match import INITIAL
from selfplay_pool import run_dynamic


def entry(i):
    moves=[f'{i%12+1}i{i%12+1}h']
    return dict(initial=INITIAL,moves=moves,id=history_id(INITIAL,moves),
                sfen=f'board{i} b - 2',score=.5)


class DiversifiedStartsTest(unittest.TestCase):
    def test_every_game_gets_one_start_without_replacement_and_resume_is_stable(self):
        bank=[dict(id=str(i),moves=['12i12h']) for i in range(2048)]
        assigned=[]
        for iteration in range(543,563):
            rows=assign_starts(bank,44,2,iteration,543,17,1.)
            self.assertEqual(len(rows),88)
            assigned.extend(r['id'] for r in rows.values())
            self.assertEqual(rows,assign_starts(bank,44,2,iteration,543,17,1.))
        self.assertEqual(len(set(assigned)),1760)
        self.assertEqual(assign_starts([],44,2,543,543,17,0.),{})
        with self.assertRaisesRegex(ValueError,'exhausted'):
            assign_starts(bank[:87],44,2,543,543,17,1.)
        with self.assertRaisesRegex(ValueError,'first iteration'):
            assign_starts(bank,44,2,542,543,17,1.)

    def test_bank_rejects_duplicates_bad_history_and_outside_balance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bank.json';rows=[entry(0),entry(1)]
            path.write_text(json.dumps(dict(positions=rows)))
            self.assertEqual(len(load_bank(path)),2)
            for change in ('score','history','duplicate_board','duplicate_history'):
                bad=copy.deepcopy(rows)
                if change=='score':bad[0]['score']=.9
                if change=='history':bad[0]['moves']=['not-a-move']
                if change=='duplicate_board':bad[1]['sfen']=bad[0]['sfen']
                if change=='duplicate_history':bad[1]=bad[0]
                path.write_text(json.dumps(dict(positions=bad)))
                with self.assertRaises(ValueError):load_bank(path)

    def test_balance_does_not_accept_a_proved_mate_or_repeated_position(self):
        analysis=dict(root_score=.5,proven_mate=False,all_root_moves_lost=False,
            root_prior_occurrences=0,best_move='12i12h',
            moves=[dict(move='12i12h',direct_repetition_draw=False)])
        self.assertTrue(acceptable(analysis))
        for change in (dict(root_score=.7),dict(proven_mate=True),dict(all_root_moves_lost=True),
                       dict(root_prior_occurrences=1),dict(root_score=float('nan')),
                       dict(moves=[dict(move='12i12h',direct_repetition_draw=True)])):
            self.assertFalse(acceptable({**analysis,**change}))

    def test_forks_differ_only_in_start_probability_and_preserve_optimizer_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';(source/'ckpt').mkdir(parents=True)
            (source/'ckpt/iter_0542.pt').write_bytes(b'network-and-optimizer-state')
            (source/'loop_config.json').write_text(json.dumps(dict(python=sys.executable,
                root_policy_temp=1.25,optimizer='muon_adamw',safe_sampling=True,safe_policy=True,
                sims=1024,train_steps=200,dynamic_games=True)))
            replay=source/'games/iter_000542/game_0.json';replay.parent.mkdir(parents=True)
            replay.write_text('{}');binary=root/'engine';binary.write_bytes(b'engine')
            manifest=prepare_branches(source,542,root/'experiment',binary,root/'bank.json')
            a,b=manifest['branches']
            self.assertEqual({k for k in a['settings'] if a['settings'][k]!=b['settings'][k]},
                             {'start_probability'})
            for branch in (a,b):
                run=Path(branch['run_dir'])
                self.assertEqual((run/'ckpt/current.pt').read_bytes(),b'network-and-optimizer-state')
                self.assertEqual((run/'games/iter_000542/game_0.json').stat().st_mtime_ns,
                                 replay.stat().st_mtime_ns)
                self.assertIn('--safe-sampling',branch['command'])
                self.assertIn('--safe-policy',branch['command'])
                self.assertEqual(branch['command'][branch['command'].index('--start-bank-first-iteration')+1],'543')
            cmd=evaluation_command(root,['standard','diversified'],200,202613000,'evaluation')
            self.assertIn('--proof-aware',cmd);self.assertIn('--royal-filter',cmd)
            self.assertNotIn('--start-bank',cmd)

    def test_pool_transmits_full_prefix_and_counts_only_continuation_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);engine=root/'engine'
            engine.write_text('''#!/usr/bin/env python3
import sys,json,pathlib
args=sys.stdin.readline().split()[1:];a=dict(zip(args[::2],args[1::2]))
p=pathlib.Path(a['--out']);p.mkdir(parents=True,exist_ok=True)
prefix=pathlib.Path(a['--start-moves-file']).read_text().split() if '--start-moves-file' in a else []
(p/'game_test.json').write_text(json.dumps(dict(prefix=prefix)))
print('game 0: 12 plies, fourfold, result 0',flush=True)
''');engine.chmod(0o755)
            starts={(0,0):dict(moves=['12i12h','12d12e'])}
            plies,count=run_dynamic(str(engine),[123],1,2,17,543,root/'games','',starts=starts)
            self.assertEqual((plies,count),(24,2))
            self.assertEqual(json.loads((root/'games/worker_0000/game_0000/game_test.json').read_text())['prefix'],starts[0,0]['moves'])
            self.assertEqual(json.loads((root/'games/worker_0000/game_0001/game_test.json').read_text())['prefix'],[])


if __name__=='__main__':unittest.main()
