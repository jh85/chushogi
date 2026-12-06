"""Measure feature and hidden-unit use on the disjoint 742 development set."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import stacked_nnue742 as exp
import scale742_fit as source
from common import save, sha


SEEDS = (1234210, 1234211, 1234212)
WIDTH = 2048
FIRST = SECOND = 32
RUN = exp.RUN / 'ft2048-32x32-u3648'
OUT = exp.OUT / 'ft2048-32x32-u3648' / 'usage.json'


def main():
    torch.set_num_threads(1)
    exp.FT = WIDTH
    rows = source.load_rows('development')
    original = exp.base.train.base.read_net(source.data.pilot.NET, 16)
    ids, _, _, material = source.tensors(rows, original)
    report = {}
    for seed in SEEDS:
        folder = RUN / str(seed)
        checkpoint = torch.load(folder/'last.pt', map_location='cpu', weights_only=True)
        if checkpoint['step'] != 3648:
            raise ValueError(f'seed {seed} is not complete')
        model = exp.StackedNNUE(original, seed, FIRST, SECOND)
        model.load_state_dict(checkpoint['model'])
        model.eval()
        n = ids.shape[0] * ids.shape[1]
        feature_active = np.zeros(WIDTH-1)
        feature_mean_abs = np.zeros(WIDTH-1)
        feature_gradient = np.zeros(WIDTH-1)
        h1_active = np.zeros(FIRST)
        h1_saturated = np.zeros(FIRST)
        h2_active = np.zeros(SECOND)
        h2_saturated = np.zeros(SECOND)
        h2_contribution = np.zeros(SECOND)
        for start in range(0, len(ids), 16):
            x = ids[start:start+16]
            signs = x.sign().unsqueeze(-1)
            with torch.no_grad():
                ft = (model.table[x.abs()] * signs).sum(-2).clamp(-1, 1)
            ft = ft.reshape(-1, WIDTH-1).detach().requires_grad_(True)
            pre1 = F.linear(ft, model.mix1, model.bias1)
            h1 = 2*pre1.clamp(0, 1)-1
            pre2 = F.linear(h1, model.mix2, model.bias2)
            h2 = 2*pre2.clamp(0, 1)-1
            score = h2 @ model.output
            grad, = torch.autograd.grad(score.sum(), ft)
            with torch.no_grad():
                feature_active += (ft.abs() > .05).sum(0).numpy()
                feature_mean_abs += ft.abs().sum(0).numpy()
                feature_gradient += grad.abs().sum(0).numpy()
                h1_active += (h1.abs() > .05).sum(0).numpy()
                h1_saturated += (h1.abs() > .95).sum(0).numpy()
                h2_active += (h2.abs() > .05).sum(0).numpy()
                h2_saturated += (h2.abs() > .95).sum(0).numpy()
                h2_contribution += (h2 * model.output).abs().sum(0).numpy()
        denom = n
        output = model.output.detach().numpy().astype(np.float64)
        effective = float(output.__abs__().sum()**2 / max(np.square(output).sum(), 1e-12))
        quant_output = exp.base.train.fine.residual_weights(output).astype(np.float64)
        quant_effective = float(quant_output.__abs__().sum()**2 /
                                max(np.square(quant_output).sum(), 1e-12))
        report[str(seed)] = dict(
            step=checkpoint['step'], fit_seconds=checkpoint['seconds'],
            checkpoint_sha256=sha(folder/'last.pt'), network_sha256=sha(folder/'candidate.nnue'),
            positions=denom,
            feature_nonzero_usage_rate=(feature_active/denom).tolist(),
            feature_mean_abs=(feature_mean_abs/denom).tolist(),
            feature_mean_abs_score_gradient=(feature_gradient/denom).tolist(),
            feature_channels_used=int((feature_active>0).sum()),
            hidden1_active_rate=(h1_active/denom).tolist(),
            hidden1_saturated_rate=(h1_saturated/denom).tolist(),
            hidden1_active_units=int((h1_active>0).sum()),
            hidden2_active_rate=(h2_active/denom).tolist(),
            hidden2_saturated_rate=(h2_saturated/denom).tolist(),
            hidden2_active_units=int((h2_active>0).sum()),
            hidden2_mean_abs_output_contribution=(h2_contribution/denom).tolist(),
            float_output_nonzero_units=int((output != 0).sum()),
            float_output_effective_units=effective,
            export_output_nonzero_units=int((quant_output != 0).sum()),
            export_output_effective_units=quant_effective)
    save(OUT, dict(driver=sha(__file__), development=sha(source.data.OUT/'development.json.gz'),
                   training_seeds=list(SEEDS), feature_width=WIDTH, first=FIRST, second=SECOND,
                   threshold=.05, saturation_threshold=.95, results=report))
    print(json.dumps({s:dict(feature_channels_used=d['feature_channels_used'],
        hidden1_active_units=d['hidden1_active_units'], hidden2_active_units=d['hidden2_active_units'],
        export_output_nonzero_units=d['export_output_nonzero_units'],
        export_output_effective_units=d['export_output_effective_units'])
        for s,d in report.items()}, indent=2))


if __name__ == '__main__':
    main()
