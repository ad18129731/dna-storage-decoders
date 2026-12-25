"""Plot the controlled ablation and independent drift-state diagnostic."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT=Path(__file__).resolve().parent

def read(name):
    with (ROOT/name).open() as f:return list(csv.DictReader(f))


def main():
    ink='#142C40';slate='#536A7A';colors=['#687B8B','#D18936','#557EA8','#00867C']
    arms=['D-APP','Output only','Alignment only','D-AGP']
    kinds=['posterior','extrinsic']
    summary=read('summary.csv');convergence=read('convergence.csv');drift=read('drift_summary.csv')
    rows={(r['feedback'],r['method']):r for r in summary if r['alpha100']=='all'}
    n=int(rows['posterior','D-APP']['n'])
    plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':slate,'ytick.color':slate,'font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(2,2,figsize=(13,8.2),layout='constrained')
    for ax in axes.flat:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#e4eaed',lw=.8);ax.set_axisbelow(True)
    ax=axes[0,0]
    x=np.arange(len(arms));r=[rows['posterior',m] for m in arms]
    ax.bar(x,[float(u['first_ldpc_errors']) for u in r],color=colors,width=.66)
    ax.set_xticks(x,arms);ax.set_ylabel('Mean wrong symbols per block');ax.set_title('A. After first LDPC pass',loc='left',fontweight='bold')
    for j,u in enumerate(r):ax.text(j,float(u['first_ldpc_errors'])+20,f"{float(u['first_ldpc_errors']):.0f}",ha='center')
    ax.set_ylim(0,max(float(u['first_ldpc_errors']) for u in r)*1.17)
    for ax,kind in zip((axes[0,1],axes[1,0]),kinds):
        for m,c in zip(arms,colors):
            trace=[r for r in convergence if r['alpha100']=='all' and r['feedback']==kind and r['method']==m]
            ax.plot([int(r['round']) for r in trace],[float(r['mean_errors']) for r in trace],lw=2.2,label=m,color=c)
        ax.set_xlabel('Outer round');ax.set_ylabel('Mean wrong symbols per block');ax.set_xticks([1,5,10,15,20]);ax.set_title(('B. Posterior' if kind=='posterior' else 'C. Extrinsic')+' feedback',loc='left',fontweight='bold')
        ax.legend(frameon=False,fontsize=8,ncol=2)
    ax=axes[1,1]
    picked=[r for r in drift if r['metric']=='drift_map_accuracy'];x=np.arange(len(picked))
    for j,mode in enumerate(('full','screened')):
        ax.bar(x+(j-.5)*.34,[float(u[mode]) for u in picked],width=.34,label=mode.capitalize(),color=[colors[0],colors[3]][j])
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xticks(x,[f"{u['reads']} reads\nα={float(u['alpha100'])/100:.2f}" for u in picked]);ax.set_ylabel('Drift-state MAP accuracy');ax.set_ylim(0,1);ax.legend(frameon=False);ax.set_title('D. First-pass alignment against simulation truth',loc='left',fontweight='bold')
    fig.suptitle(f'How alphabet screening changes decoding\nA–C: {n} fresh matched blocks at 100 reads  |  D: 200 matched words per setting',fontsize=15,fontweight='bold')
    fig.savefig(ROOT/'mechanism.png',dpi=180)
    fig.savefig(ROOT/'mechanism.pdf')

if __name__=='__main__':main()
