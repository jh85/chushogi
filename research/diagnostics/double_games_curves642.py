"""Plot the frozen native MAE and float validation-loss curves on both corpora."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RESULTS = Path(__file__).resolve().parents[1]/'results'
OUT = RESULTS/'double-games642'


def main():
    curves = [json.loads((RESULTS/folder/'summary.json').read_text())['curves']
              for folder in ('duration642','double-games642')]
    fig,axes = plt.subplots(2,2,figsize=(9,6),layout='constrained',sharex=True,sharey='row')
    for col,width in enumerate(('16','1024')):
        axes[0,col].set_title(f'{int(width):,} channels')
        for label,data,color,style in zip(('967 games','1,934 games'),curves,
                                           ('#666666','#066b73'),('--','-'),strict=True):
            rows = data[width]
            epochs = [r['epoch'] for r in rows]
            for ax,val in zip(axes[:,col],([100*r['native_mae'] for r in rows],
                                          [r['validation']['pooled'] for r in rows]),strict=True):
                ax.plot(epochs,val,ls=style,color=color,marker='o',ms=3.5,lw=2,label=label)
        for ax in axes[:,col]:
            ax.grid(axis='y',color='#dedede',lw=.7)
            ax.spines[['top','right']].set_visible(False)
            ax.set_xticks([1,4,8,12,16,20,24,32])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.ticklabel_format(axis='y',style='plain',useOffset=False)
        axes[1,col].set_xlabel('Training epoch')
    axes[0,0].set_ylabel('Exported value MAE (pp)')
    axes[1,0].set_ylabel('Float validation objective')
    axes[0,0].legend(frameon=False)
    fig.suptitle('NNUE validation curves after doubling the source games')
    fig.supxlabel('Three-seed means on the same 204 validation games. Lower is better for both metrics.',fontsize=9)
    fig.savefig(OUT/'learning-curves.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    main()
