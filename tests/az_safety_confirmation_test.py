import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'az'))
from safety_confirmation import fresh_seed,prepare_confirmation,sha256


class ConfirmationTest(unittest.TestCase):
    def test_seed_ranges_do_not_reuse_any_original_opening_seed(self):
        fresh_seed(202611500,200,202611110,200)
        fresh_seed(310,20,110,200)
        for seed in (110,111,200,309):
            with self.assertRaisesRegex(ValueError,'overlap'):fresh_seed(seed,200,110,200)

    def fixture(self,root):
        source=root/'experiment';code=source/'source/az';code.mkdir(parents=True)
        (code/'checkpoint_tournament.py').write_text('# frozen tournament\n')
        binary=source/'bin';binary.mkdir()
        for name in ('chushogi-az','chushogi-gen'):(binary/name).write_bytes(name.encode())
        checkpoints=[]
        for name in ('baseline','safety'):
            cp=source/'branches'/name/'ckpt/iter_0442.pt';cp.parent.mkdir(parents=True);cp.write_bytes(name.encode())
            checkpoints.append(str(cp))
        config=dict(checkpoints=checkpoints,seed=202611110,pairs=200,sims=1024,
            opening_plies=8,mate_nodes=5000,probe_depth=3,probe_nodes=2000,workers=44,
            eval_max_batch=128,eval_batch_wait_ms=1.,eval_tcp_nodelay=True,
            proof_aware=True,royal_filter=True,az=str(binary/'chushogi-az'),gen=str(binary/'chushogi-gen'))
        (source/'final_strength').mkdir()
        (source/'final_strength/config.json').write_text(json.dumps(config))
        (source/'status.json').write_text(json.dumps(dict(status='complete')))
        protocol=dict(python=sys.executable,engine_sha256=sha256(binary/'chushogi-az'),
            generator_sha256=sha256(binary/'chushogi-gen'),
            python_source_sha256={'checkpoint_tournament.py':sha256(code/'checkpoint_tournament.py')})
        (source/'protocol.json').write_text(json.dumps(protocol))
        return source,config

    def test_confirmation_keeps_models_engines_and_search_fixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,config=self.fixture(root);out=root/'confirm'
            p=prepare_confirmation(source,out)
            cmd=p['command']
            self.assertEqual(p['checkpoints'],config['checkpoints'])
            self.assertEqual(cmd[cmd.index('--seed')+1],'202611500')
            for key in ('sims','workers','mate_nodes','probe_depth','probe_nodes','az','gen'):
                self.assertEqual(cmd[cmd.index('--'+key.replace('_','-'))+1],str(config[key]))
            self.assertIn('--proof-aware',cmd);self.assertIn('--royal-filter',cmd)
            self.assertNotIn('--safe-policy',cmd)
            self.assertTrue((out/'worker.py').is_file())
            self.assertEqual(json.loads((source/'final_strength/config.json').read_text()),config)
            with self.assertRaises(FileExistsError):prepare_confirmation(source,out)

    def test_changed_frozen_engine_is_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,config=self.fixture(root);out=root/'confirm'
            Path(config['az']).write_bytes(b'changed engine')
            with self.assertRaisesRegex(RuntimeError,'artifact changed'):prepare_confirmation(source,out)
            self.assertFalse(out.exists())


if __name__=='__main__':unittest.main()
