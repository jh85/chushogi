"""Plot the float objective and exported value error from the duration study."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RESULTS = Path(__file__).resolve().parents[1]/'results/duration642'


def main():
    study = json.loads((RESULTS/'config.json').read_text())
    fig,axes = plt.subplots(1,3,figsize=(11,3.9),layout='constrained')
    panels = [('Training objective','training'),('Held-out objective','validation'),
              ('Held-out value error (pp)','native_mae')]
    for ax,(title,key) in zip(axes,panels):
        ax.axvline(16,ls='--',color='#777777',lw=1,zorder=0)
        for width,color in [(16,'#167278'),(1024,'#b84d23')]:
            values = []
            for ep in study['epochs']:
                observations = [json.loads((RESULTS/f'w{width}-s{s}'/f'epoch-{ep:02d}.json').read_text())
                                for s in study['seeds']]
                values.append([o[key]*100 if key=='native_mae' else o[key]['pooled'] for o in observations])
            epochs = study['epochs']
            ax.fill_between(epochs,[min(v) for v in values],[max(v) for v in values],color=color,alpha=.12)
            ax.plot(epochs,[sum(v)/len(v) for v in values],color=color,marker='o',ms=3.5,lw=2,label=f'{width:,} channels')
        ax.set(title=title,xlabel='Epoch',xticks=[1,8,16,24,32])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
        ax.grid(axis='y',color='#dfdfdf',lw=.65)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle('Chu shogi NNUE learning curves on a fixed training corpus',fontsize=15)
    fig.supxlabel('Lines show three-seed means. Shading spans the seeds. The dashed line marks the original stop at epoch 16.',
                  fontsize=9,color='#494949')
    fig.savefig(RESULTS/'learning-curves.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    main()
