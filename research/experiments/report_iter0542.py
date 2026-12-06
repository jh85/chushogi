"""Audit paired openings and report the completed fixed-sample checkpoint suite."""
from collections import Counter
import gzip
import json
import math
import re
from pathlib import Path
import statistics

from iter0542 import CELLS, CHECKPOINT, CPUS, NET_HASH, NNUE, PAIRS, SEED
from match import INITIAL, Player, opening

OUT = Path('research/results/iter0542')


def read_cell(ref, name, evaluator, ms):
    with gzip.open(OUT/(name+'.json.gz'), 'rt') as f:
        cell = json.load(f)[name]
    games = cell['games']
    assert len(games) == PAIRS*2
    blocks = cell['config']['blocks']
    assert len(blocks) == len(CPUS)
    pairs_per_cpu = PAIRS // len(CPUS)
    for lane, cfg in enumerate(blocks):
        assert cfg['a'] == (NNUE if evaluator=='nnue' else evaluator) and cfg['b']=='az'
        assert cfg['files'][cfg['checkpoint']]==CHECKPOINT and cfg['ms']==ms
        if evaluator == 'nnue':
            assert cfg['files'][NNUE] == NET_HASH
        assert cfg['cpu'] == CPUS[lane] and cfg['seed'] == SEED + lane * pairs_per_cpu
        assert cfg['pairs'] == pairs_per_cpu and cfg['all_openings'] == bool(lane)
        assert cfg['qdepth'] == 2 and cfg['threads'] == 1 and cfg['gpu'] == 'none'
        assert cfg['opt_a'] == cfg['opt_b'] == []
        assert cfg['rules']=='lishogi' and cfg['occurrences']==4 and cfg['cap']==1000
        assert cfg['grace']==40 and cfg['az_mate_nodes']==5000 and cfg['az_probe_depth']==3
        assert cfg['az_probe_nodes']==2000 and cfg['az_batch']==1 and cfg['az_sims']==1000000
    for i in range(PAIRS):
        a,b=games[2*i:2*i+2]
        n=10 if i else 0
        expected,_=opening(ref,n,SEED+i)
        assert a['pair']==b['pair']==i and (a['side_a'],b['side_a'])==(0,1)
        assert a['opening']==b['opening']==n and a['moves'][:n]==b['moves'][:n]==expected
        assert a['cpu'] == b['cpu'] == CPUS[i // pairs_per_cpu]
    # Characterize the fixed ply cap. The adjudicated scores stay as recorded.
    capped=[]
    for g in games:
        if g['reason']!='moveLimit':
            continue
        ref.cmd(f"position sfen {INITIAL} moves " + ' '.join(g['moves']), 'ok')
        sfen=ref.cmd('sfen','sfen')
        roles=re.findall(r'\+?[a-zA-Z]',sfen.split()[0])
        royals=[sum(r in pieces for r in roles) for pieces in (('K','+E'),('k','+e'))]
        capped.append((len(roles),max(royals)>1))
    cell['capped']=capped
    return cell


def pct(p):
    return f'{100*p:.1f}%'


def median_depth(histogram):
    depths = Counter({int(depth): count for depth, count in histogram.items()})
    return statistics.median(depths.elements())


def main():
    cells={}
    ref=Player('./chushogi-gen','')
    try:
        for evaluator,ms in CELLS:
            name=f'{evaluator}-{ms}'
            cells[name]=read_cell(ref,name,evaluator,ms)
    finally:
        ref.close()
    lines=['# Trained AlphaZero comparison, iteration 542','',
           'Scores and win–draw–loss counts are from the alpha-beta player’s perspective. '
           'Each row covers all 32 prespecified opening pairs. Both colors of every opening '
           'were played at each control. Games used one CPU core per board and no GPU. '
           'Each clock had 40 ms of common allowance. Intervals are individual 95% paired '
           'Hoeffding intervals. The same opening seeds recur across rows.','',
           '| Evaluator | Time/move | W–D–L | Score | 95% interval | Clock losses, AB / AZ |',
           '|---|---:|---:|---:|---:|---:|']
    diagnostics=[]
    for name,cell in cells.items():
        s=cell['summary']
        games=cell['games']
        scores=[g['score'] for g in games]
        pair_scores = [statistics.mean(scores[i:i+2]) for i in range(0, len(scores), 2)]
        mean = statistics.mean(pair_scores)
        radius = math.sqrt(math.log(40) / (2 * len(pair_scores)))
        interval = [max(0, mean - radius), min(1, mean + radius)]
        assert all(math.isclose(a,b) for a,b in zip(interval, s['interval95'], strict=True))
        assert math.isclose(mean,s['score'])
        assert (scores.count(1),scores.count(.5),scores.count(0)) == (s['wins'],s['draws'],s['losses'])
        label='NNUE' if s['player_a']=='nnue' else 'Handcrafted'
        lines.append(f"| {label} | {s['ms']} ms | {s['wins']}–{s['draws']}–{s['losses']} | "
                     f"{pct(s['score'])} | {pct(interval[0])}–{pct(interval[1])} | "
                     f"{s['time_losses_a']} / {s['time_losses_b']} |")
        a=s['diagnostics']['a']
        b=s['diagnostics']['b']
        diagnostics.append(f"| {label} | {s['ms']} ms | {s['mean_plies']:.1f} | {a['median_nodes']:g} | "
                           f"{median_depth(a['depth_histogram']):g} | "
                           f"{b['median_nodes']:g} | {a['median_ms']:.1f} / {b['median_ms']:.1f} | "
                           f"{(a['think_seconds']+b['think_seconds'])/3600:.2f} |")
    principal = [cells[f'nnue-{ms}']['summary'] for ms in (250, 1000)]
    findings = []
    for result in principal:
        score = result['score']
        leader = 'The players tied'
        if score > .5:
            leader = 'NNUE led'
        elif score < .5:
            leader = 'AlphaZero led'
        findings.append(f"{leader} at {result['ms']} ms.")
    if all(s['interval95'][0] <= .5 <= s['interval95'][1] for s in principal):
        findings.append('Both paired intervals include 50%, leaving the strength ordering unresolved.')
    lines.extend(['',' '.join(findings),'','## Search and adjudication','',
                  '| Evaluator | Time/move | Mean plies | Median AB nodes | Median AB depth | Median AZ visits | Median AB / AZ decision (ms) | Total decision-hours |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|',*diagnostics,''])
    for name,cell in cells.items():
        counts=Counter(g['reason'] for g in cell['games'])
        outcomes=', '.join(f'{n} {reason}' for reason,n in sorted(counts.items()))
        board=[g['score'] for g in cell['games'] if g['reason']!='time']
        details=f'{len(board)} games finished within the clock'
        if board: details+=f', scoring {pct(statistics.mean(board))} for alpha-beta'
        capped=cell['capped']
        if capped:
            men=statistics.median(pieces for pieces,_ in capped)
            multiple=sum(multi for _,multi in capped)
            details+=f'. The capped boards had a median of {men:g} pieces. {multiple} of {len(capped)} had a side with multiple royals'
        lines.append(f'- **{name}.** {outcomes}. {details}. [Game records]({name}.json.gz)')
    lines.extend(['','## Evaluator differences against the shared opponent','',
                  'Within each opening pair, compare the two-game NNUE score against AZ '
                  'to the two-game handcrafted score against AZ. These are descriptive '
                  'common-opponent contrasts. The earlier direct evaluator matches are '
                  'reported in the [experiment log](../../EXPERIMENTS.md).',''])
    for ms in (250,1000):
        neural=cells[f'nnue-{ms}']['games']
        hand=cells[f'handcrafted-{ms}']['games']
        delta=[sum(neural[j]['score']-hand[j]['score'] for j in (i,i+1))/2
               for i in range(0,len(neural),2)]
        higher=sum(d>0 for d in delta)
        level=sum(d==0 for d in delta)
        lower=sum(d<0 for d in delta)
        lines.append(f'- At {ms} ms, the NNUE score difference was {100*statistics.mean(delta):+.1f} '
                     f'percentage points. It scored higher on {higher} opening pairs, '
                     f'equally on {level}, and lower on {lower}.')
    lines.extend(['','Scores conditional on finishing within the clock are descriptive. '
                  'Time forfeits count in the primary result. Search nodes and MCTS visits count '
                  'different operations. The match uses CPU FP32 inference at batch one. '
                  'Decision-hours sum completed go-to-bestmove intervals across boards. Setup, referee time, '
                  'and any timed-out decisions are excluded. '
                  'Relative strength on GPU hardware, under different clocks, or with different '
                  'network training data requires a separate experiment.','',
                  'The full moves, per-decision diagnostics, and per-block configuration manifests '
                  'are in the compressed archives alongside this report. Every game was replayed '
                  'by the referee and every opening independently regenerated from its assigned seed. '
                  'The separate calibration games are excluded. See [the frozen protocol](../../experiments/iter0542.md).',''])
    pairs = math.ceil(math.log(40) / (2 * .10 ** 2))
    lines.extend(['## Cost of a higher-precision replication', '',
                  f'A fresh fixed sample of {pairs} independent opening pairs ({2*pairs} games) '
                  'per control gives a 95% Hoeffding half-width of at most ten percentage '
                  'points under the same assumptions. Use new opening seeds and freeze the '
                  'players and adjudication before play. The estimates below scale the observed '
                  'decision time for NNUE against iteration 542 to that sample size.', ''])
    for ms in (250, 1000):
        diagnostics = cells[f'nnue-{ms}']['summary']['diagnostics']
        hours = sum(d['think_seconds'] for d in diagnostics.values()) / 3600
        lines.append(f'- {ms} ms per move requires an estimated {hours*pairs/PAIRS:.0f} decision-hours.')
    lines.append('')
    (OUT/'REPORT.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
