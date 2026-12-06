"""Plot the development-only checkpoint selection and optimization curves."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1]/'results/nonlinear-early642'


def main():
    result = json.loads((OUT/'selection/config.json').read_text())
    means = result['means']
    epochs = sorted(map(int,means))
    chosen = result['chosen']
    fig,axes = plt.subplots(1,2,figsize=(9.2,3.6),layout='constrained')
    ordering,loss = axes
    for ax in axes:
        ax.axvline(chosen,color='#596471',ls=':',lw=1)
        ax.set_xlabel('Training epoch')
        ax.set_xticks([0,4,8,16,24,32])
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',color='#e0e2e5',lw=.6)
    seeds = sorted(result['curves'])
    for i,seed in enumerate(seeds):
        curve = json.loads((OUT/f'curve-{seed}.json').read_text())['curve']
        ordering.plot(epochs,[100*curve[str(e)]['ordering'] for e in epochs],
                      color='#9ca6af',lw=.9,alpha=.8,label='Individual seed' if i==0 else None)
    ordering.plot(epochs,[100*means[str(e)]['ordering'] for e in epochs],color='#17639d',
                  marker='o',ms=3.5,label='Three-seed mean')
    ordering.set_ylabel('Teacher move-order agreement (%)')
    for key,name,color in [('development','Development','#17639d'),('training','Training','#a54c1b')]:
        loss.plot(epochs,[means[str(e)][key] for e in epochs],label=name,color=color,marker='o',ms=3.5)
    loss.set_ylabel('Combined loss')
    for ax in axes:
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle(f'Reduced-rate NNUE on development games  ·  selected epoch {chosen}',fontsize=12)
    fig.savefig(OUT/'development-curves.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    main()
