"""Plot matched validation metrics for the two wide NNUE training objectives."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

OUT = Path(__file__).resolve().parents[1]/'results/wide-objective642'


def main():
    curves = json.loads((OUT/'summary.json').read_text())['curves']
    fig,axes = plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
    for ax,key,title in zip(axes,('native_mae','native_ordering'),
                            ('Teacher-value error (pp, lower is better)','Sibling ordering (%, higher is better)'),strict=True):
        for arm,label,color,style in [('value','Value only','#066b73','-'),
                                      ('joint','Value + ranking','#9b4526','--')]:
            rows = curves[arm]
            ax.plot([r['epoch'] for r in rows],[100*r[key] for r in rows],marker='o',ms=3.5,
                    lw=2,color=color,ls=style,label=label)
        ax.set(title=title,xlabel='Training epoch',xticks=[1,4,8,12,16,20,24,32])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
        ax.grid(axis='y',color='#dedede',lw=.7)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle('1,024-channel NNUE on the same 204 validation games')
    fig.supxlabel('Three-seed means from the native integer exports. The prespecified endpoint is epoch 32.',fontsize=9)
    fig.savefig(OUT/'learning-curves.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    main()
