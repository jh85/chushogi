"""Tests for parameter-matched models, Conv-aware Muon, JCSA AZ rules, and regression gating."""
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "az"))

import model as M
from eval_server import Server
from optimizers import ConvAwareMuon, Optimizers
from run_loop import apply_regression_gate
from train import compute_lr

torch.set_num_threads(1)


class ModelsAndOptimizersTest(unittest.TestCase):
    def test_three_architectures_parameter_parity_and_shapes(self):
        x = torch.randn(2, M.NUM_PLANES, 12, 12)
        counts = {}
        for arch in M.ARCHS:
            net = M.build_model(arch)
            counts[arch] = M.count_parameters(net)
            policy, wdl = net(x)
            self.assertEqual(policy.shape, (2, M.POLICY_SIZE))
            self.assertEqual(wdl.shape, (2, 3))
            loss = policy.square().mean() + wdl.square().mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
        ref = counts["transformer"]
        for arch, n in counts.items():
            rel = abs(n - ref) / ref
            self.assertLess(rel, 0.01, f"{arch} params {n} differ >1% from {ref}")

    def test_checkpoint_auto_detection_and_eval_server_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # Legacy transformer checkpoint (no model_config / no arch in config)
            legacy_net = M.ChuNet(16, 1, 4)
            legacy_path = tmp / "legacy.pt"
            torch.save({"model": legacy_net.state_dict(), "step": 10,
                        "config": {"d_model": 16, "blocks": 1, "heads": 4}},
                       legacy_path)
            loaded, cfg = M.load_model_from_checkpoint(
                torch.load(legacy_path, weights_only=True))
            self.assertEqual(cfg["arch"], "transformer")
            self.assertIsInstance(loaded, M.ChuNet)

            # Small ResNet and FC checkpoints loaded seamlessly by Server
            for arch, kw, cls in [
                ("resnet", dict(channels=16, blocks=1, se_channels=4), M.ChuResNet),
                ("fc", dict(d_model=16, blocks=1, token_dim=32, channel_dim=32), M.ChuFCNet),
            ]:
                net = M.build_model(arch, **kw)
                ckpt = tmp / f"{arch}.pt"
                torch.save({"model": net.state_dict(), "step": 5,
                            "model_config": net.model_config}, ckpt)
                srv = Server(str(ckpt), "cpu", torch.bfloat16)
                self.assertIsInstance(srv.net, cls)
                self.assertFalse(srv.net.training)

    def test_muon_adamw_on_all_architectures_and_conv_exact_match(self):
        # ConvAwareMuon matches native torch.optim.Muon on 2D tensors
        if hasattr(torch.optim, "Muon"):
            torch.manual_seed(0)
            w1 = torch.nn.Parameter(torch.randn(16, 24))
            w2 = torch.nn.Parameter(w1.detach().clone())
            o1 = torch.optim.Muon([w1], lr=1e-3, weight_decay=0.01,
                                  momentum=0.95, nesterov=True, ns_steps=5,
                                  adjust_lr_fn="match_rms_adamw")
            o2 = ConvAwareMuon([w2], lr=1e-3, weight_decay=0.01,
                               momentum=0.95, nesterov=True, ns_steps=5,
                               adjust_lr_fn="match_rms_adamw")
            for _ in range(3):
                g = torch.randn_like(w1)
                w1.grad = g.clone()
                w2.grad = g.clone()
                o1.step()
                o2.step()
            torch.testing.assert_close(w1, w2, rtol=1e-5, atol=1e-6)

        x = torch.randn(2, M.NUM_PLANES, 12, 12)
        for arch, kw in [
            ("transformer", dict(d_model=16, blocks=1, heads=4)),
            ("resnet", dict(channels=16, blocks=1, se_channels=4)),
            ("fc", dict(d_model=16, blocks=1, token_dim=32, channel_dim=32)),
        ]:
            torch.manual_seed(42)
            net = M.build_model(arch, **kw)
            opt = Optimizers(net, "muon_adamw", lr=1e-3, muon_warmup_steps=5)
            for _ in range(2):
                opt.set_lr(1e-3)
                opt.zero_grad()
                p, v = net(x)
                (p.square().mean() + v.square().mean()).backward()
                opt.step()
            clone = copy.deepcopy(net)
            buf = io.BytesIO()
            torch.save({"optimizer": opt.state_dict()}, buf)
            buf.seek(0)
            opt2 = Optimizers(clone, "muon_adamw", lr=1e-3, muon_warmup_steps=5)
            opt2.load_checkpoint(torch.load(buf, weights_only=True))
            opt.set_lr(1e-3)
            opt2.set_lr(1e-3)
            for m, o in ((net, opt), (clone, opt2)):
                o.zero_grad()
                p, v = m(x)
                (p.square().mean() + v.square().mean()).backward()
                o.step()
            for a, b in zip(net.parameters(), clone.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)


class JcsaRulesAndGateTest(unittest.TestCase):
    def test_chushogi_az_jcsa_rules_command_and_selfplay(self):
        az_bin = ROOT / "chushogi-az"
        gen_bin = ROOT / "chushogi-gen"
        if not (az_bin.exists() and gen_bin.exists()):
            self.skipTest("chushogi-az / chushogi-gen not built")

        # Lance moving inside promotion zone to back rank without capture:
        # promotes under Lishogi, cannot promote under JCSA (R-P4).
        sfen = "6k5/11L/12/12/12/12/12/12/12/12/12/6K5 b - 1"
        def legal_indices(rules):
            out = subprocess.check_output(
                [str(az_bin)],
                input=f"rules {rules}\nposition sfen {sfen}\nlegal-index\nquit\n",
                text=True,
            )
            for line in out.splitlines():
                if line.startswith("legal-index"):
                    return set(line.split()[1:])
            raise AssertionError(out)

        lishogi_moves = legal_indices("lishogi")
        jcsa_moves = legal_indices("jcsa")
        self.assertGreater(len(lishogi_moves), len(jcsa_moves))

        # Selfplay under --rules jcsa writes "rules":"jcsa" and replays legally under JCSA
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.check_output(
                [str(az_bin)],
                input=(f"selfplay --games 1 --sims 8 --batch 4 --seed 11 "
                       f"--rules jcsa --out {tmp}\nquit\n"),
                text=True,
            )
            self.assertIn("game 0:", out)
            rec_path = next(Path(tmp).glob("game_*.json"))
            rec = json.loads(rec_path.read_text())
            self.assertEqual(rec["selfplay"]["rules"], "jcsa")
            moves = rec["moves"]
            tail = (" moves " + " ".join(moves)) if moves else ""
            replay = subprocess.check_output(
                [str(gen_bin)],
                input=f"rules jcsa\nposition sfen {rec['initial']}{tail}\nstatus\nquit\n",
                text=True,
            ).splitlines()
            self.assertEqual(replay[0], "ok")
            self.assertEqual(replay[1], "ok")

    def test_regression_gate_promote_hold_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            anchor = tmp / "anchor.pt"
            best = tmp / "best.pt"
            current = tmp / "current.pt"
            cand = tmp / "iter_0009.pt"
            anchor.write_bytes(b"v0")
            best.write_bytes(b"v0")
            current.write_bytes(b"v1")
            cand.write_bytes(b"v1")

            # 1. Promotion when best == anchor (deduplicated to anchor in summary)
            summary = [dict(later=str(cand.resolve()), earlier=str(anchor.resolve()),
                            games=40, wins=24, draws=4, losses=12, score=0.65)]
            v = apply_regression_gate(summary, cand, best, anchor, current, 0.50, 0.45)
            self.assertEqual(v["decision"], "promoted")
            self.assertEqual(best.read_bytes(), b"v1")

            # 2. Hold zone (0.45 <= score < 0.50): best stays v1, current stays v2
            cand2 = tmp / "iter_0019.pt"
            cand2.write_bytes(b"v2")
            current.write_bytes(b"v2")
            summary2 = [dict(later=str(cand2.resolve()), earlier=str(best.resolve()),
                             games=40, wins=18, draws=2, losses=20, score=0.475)]
            v2 = apply_regression_gate(summary2, cand2, best, anchor, current, 0.50, 0.45)
            self.assertEqual(v2["decision"], "kept_best")
            self.assertEqual(best.read_bytes(), b"v1")
            self.assertEqual(current.read_bytes(), b"v2")

            # 3. Rollback (score < 0.45): current restored to best (v1)
            cand3 = tmp / "iter_0029.pt"
            cand3.write_bytes(b"v3")
            current.write_bytes(b"v3")
            summary3 = [dict(later=str(cand3.resolve()), earlier=str(best.resolve()),
                             games=40, wins=10, draws=4, losses=26, score=0.30)]
            v3 = apply_regression_gate(summary3, cand3, best, anchor, current, 0.50, 0.45)
            self.assertEqual(v3["decision"], "rolled_back")
            self.assertEqual(best.read_bytes(), b"v1")
            self.assertEqual(current.read_bytes(), b"v1")

    def test_lr_schedules_cosine_and_wsd(self):
        # Cosine matches legacy schedule identically
        self.assertAlmostEqual(compute_lr(0, 1e-3, 1000, 200000, "cosine"), 0.0)
        self.assertAlmostEqual(compute_lr(500, 1e-3, 1000, 200000, "cosine"), 5e-4)
        self.assertAlmostEqual(compute_lr(1000, 1e-3, 1000, 200000, "cosine"), 1e-3)
        self.assertAlmostEqual(compute_lr(200000, 1e-3, 1000, 200000, "cosine"), 1e-4)
        self.assertAlmostEqual(compute_lr(300000, 1e-3, 1000, 200000, "cosine"), 1e-4)

        # WSD stable phase (decay_start_step=0): warmup -> constant lr forever
        self.assertAlmostEqual(compute_lr(0, 5e-4, 1000, 0, "wsd", 5e-5, 0), 0.0)
        self.assertAlmostEqual(compute_lr(500, 5e-4, 1000, 0, "wsd", 5e-5, 0), 2.5e-4)
        self.assertAlmostEqual(compute_lr(1000, 5e-4, 1000, 0, "wsd", 5e-5, 0), 5e-4)
        self.assertAlmostEqual(compute_lr(500000, 5e-4, 1000, 0, "wsd", 5e-5, 0), 5e-4)

        # WSD cooldown branch: stays at lr before decay_start_step, then decays smoothly to min_lr
        self.assertAlmostEqual(compute_lr(199999, 5e-4, 1000, 20000, "wsd", 5e-5, 200000), 5e-4)
        self.assertAlmostEqual(compute_lr(200000, 5e-4, 1000, 20000, "wsd", 5e-5, 200000), 5e-4)
        self.assertAlmostEqual(compute_lr(210000, 5e-4, 1000, 20000, "wsd", 5e-5, 200000), 2.75e-4)
        self.assertAlmostEqual(compute_lr(220000, 5e-4, 1000, 20000, "wsd", 5e-5, 200000), 5e-5)
        self.assertAlmostEqual(compute_lr(250000, 5e-4, 1000, 20000, "wsd", 5e-5, 200000), 5e-5)

        # Validation catches min_lr > lr
        with self.assertRaises(ValueError):
            compute_lr(0, 1e-4, 1000, 20000, "wsd", min_lr=5e-4)


if __name__ == "__main__":
    unittest.main()
