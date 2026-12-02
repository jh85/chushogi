from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'az'))
from continue_training import block_command,safety_settings,evaluation_command

class ContinuationTest(unittest.TestCase):
    def test_blocks_do_not_restart_the_whole_hundred_iterations(self):
        original=['python','loop.py','--resume','--iterations','100','--optimizer','muon_adamw','--muon-lr-scale','1.0']
        blocks=[];completed=0
        while completed<100:
            count=min(20,100-completed)
            cmd=block_command(original,count)
            self.assertEqual(cmd[cmd.index('--iterations')+1],'20')
            self.assertEqual(cmd[cmd.index('--optimizer')+1],'muon_adamw')
            completed+=count;blocks.append((222+completed,44600+200*completed))
        self.assertEqual(blocks,[(242,48600),(262,52600),(282,56600),(302,60600),(322,64600)])
        self.assertEqual(original[original.index('--iterations')+1],'100')
    def test_partial_final_block(self):
        original=['python','loop.py','--iterations','100']
        self.assertEqual(block_command(original,7)[-1],'7')
    def test_safety_is_inherited_and_can_be_overridden_explicitly(self):
        self.assertEqual(safety_settings(dict(safe_sampling=True,safe_policy=True)),
                         dict(safe_sampling=True,safe_policy=True))
        self.assertEqual(safety_settings({},True,True),dict(safe_sampling=True,safe_policy=True))
        self.assertEqual(safety_settings(dict(safe_sampling=True,safe_policy=True),False,None),
                         dict(safe_sampling=False,safe_policy=True))
        self.assertEqual(safety_settings({}),dict(safe_sampling=False,safe_policy=False))
    def test_evaluation_keeps_protections_and_uses_disjoint_block_seeds(self):
        out=Path('/experiment')
        m=dict(branches=[dict(run_dir=str(out/'main'))],continuation=dict(
            python='python',generator=str(out/'bin/chushogi-gen'),tournament='/frozen/tournament.py',
            proof_aware_eval=True,royal_filter_eval=True,evaluation_seed=202612000))
        first=evaluation_command(out,m,462,20,1);second=evaluation_command(out,m,482,20,2)
        self.assertEqual(first[1],'/frozen/tournament.py')
        self.assertIn('--proof-aware',first);self.assertIn('--royal-filter',first)
        self.assertEqual(int(second[second.index('--seed')+1])-int(first[first.index('--seed')+1]),50)
        self.assertIn('/experiment/main/ckpt/iter_0442.pt',first)
        self.assertIn('/experiment/main/ckpt/iter_0462.pt',first)

if __name__=='__main__':unittest.main()
