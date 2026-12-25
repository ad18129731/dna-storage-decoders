"""Regenerate figures from CSV tables without loading native libraries."""
from pathlib import Path
import csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

ROOT=Path(__file__).resolve().parent
NAVY='#142D47'
TEXT='#47657B'
GREY='#DFE8EF'
COLORS=['#007568','#3957A0']
METHODS=('D-AGP','D-APP')
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':NAVY,'axes.labelcolor':TEXT,
                     'xtick.color':TEXT,'ytick.color':TEXT,'font.size':10})

def read(name):
    with (ROOT/name).open() as f:return list(csv.DictReader(f))


def clean(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=GREY,lw=.8)
    ax.tick_params(length=0,pad=6)


def main(summary):
    data=[x for x in summary if x['phase']=='main']
    fig,axs=plt.subplots(1,2,figsize=(13.4,5.9))
    fig.subplots_adjust(left=.075,right=.965,bottom=.245,top=.724,wspace=.205)
    fig.text(.036,.907,'How the assumed insertion share affects decoding',fontsize=19,weight='bold')
    fig.text(.036,.84,'100 reads    •    α = 1.80    •    100 identical input blocks at each β    •    Posterior feedback with damping 0.50',color=TEXT,fontsize=11)
    for ax,metric,label in zip(axs,['bler','total_s'],['Block error rate','Total decoder time (seconds)']):
        clean(ax)
        ax.set_title(label,loc='left',weight='bold',color=NAVY,pad=12,fontsize=12)
        for j,m in enumerate(METHODS):
            z=sorted([d for d in data if d['method']==m],key=lambda v:float(v['beta']))
            x=np.array([float(d['beta']) for d in z])
            y=np.array([float(d[metric]) for d in z])
            assert len(x)==9
            ax.plot(x,y,marker=('o','s')[j],ms=8 if not j else 6.7,color=COLORS[j],
                    lw=2.35,mec='white',mew=1.,label=m)
            win=y==y.min()
            ax.scatter(x[win],y[win],s=142 if j==0 else 95,facecolors='none',edgecolors=COLORS[j],lw=1.2,
                       marker=('o','s')[j],zorder=5)
        ax.set_xticks(x,[f'{b:.3f}'[1:] for b in x],fontsize=9.5)
        ax.set_xlim(.493,.707)
        hi=ax.get_ylim()[1]
        ax.set_ylim(-hi*.04,hi*1.06)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        if metric=='bler': ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_xlabel('Assumed insertion share β',labelpad=11,fontsize=11)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower left',ncol=2,frameon=False,
               bbox_to_anchor=(.027,.062),handlelength=2.7,columnspacing=2,fontsize=10.7)
    fig.text(.282,.092,'Outlines mark each method’s observed minimum. One failed block adds one percentage point.',color=TEXT)
    fig.text(.036,.037,'Times sum all decoder attempts, including failures and retries. Local system load varied. Calibration and input generation are excluded.',color=TEXT)
    fig.savefig(ROOT/'main.png',dpi=175)
    plt.close(fig)


def depths(summary):
    ref={(int(x['r']),x['method']):float(x['selected']) for x in read('winners.csv')}
    levels=sorted({r for r,m in ref})
    fig,ax=plt.subplots(2,2,figsize=(13.2,9.1))
    fig.subplots_adjust(left=.085,right=.966,top=.823,bottom=.133,wspace=.19,hspace=.36)
    fig.text(.036,.93,'Where the best β changes with read depth',weight='bold',fontsize=19)
    fig.text(.036,.885,'Fixed α = 1.80    •    100 blocks at 100 reads    •    9 blocks at every other depth    •    Each row uses paired inputs',color=TEXT,fontsize=11)
    for col,m in enumerate(METHODS):
        for row,metric in enumerate(['bler','mean_s']):
            a=ax[row,col]
            values=[]
            for r in levels:
                z=sorted([x for x in summary if x['phase'] in ('main','depths') and x['method']==m and int(x['r'])==r],
                          key=lambda x:float(x['beta']))
                values.append([float(d[metric]) for d in z])
                betas=[float(d['beta']) for d in z]
            arr=np.asarray(values)
            if row:arr=arr/arr.min(axis=1,keepdims=True)
            shade=np.clip(np.log2(arr)/2,0,1) if row else np.sqrt(arr)
            cmap=LinearSegmentedColormap.from_list('scale',['#F3F7FA',('#A8DAD1','#BACCEB')[col],COLORS[col]])
            a.imshow(shade,cmap=cmap,vmin=0,vmax=1,aspect='auto')
            for i,r in enumerate(levels):
                for k,b in enumerate(betas):
                    val=f'{arr[i,k]:.2f}' if row else f'{arr[i,k]:.0%}'
                    a.text(k,i,val,ha='center',va='center',fontsize=9.45,color='white' if shade[i,k]>.80 else NAVY)
                    if b==ref[r,m]:
                        a.add_patch(Rectangle((k-.48,i-.47),.96,.94,fill=False,ec='#CC5A20',lw=2.1))
            a.set_yticks(range(len(levels)),[str(r) for r in levels])
            a.set_xticks(range(len(betas)),[f'{b:.3f}'[1:] for b in betas])
            a.set_xticks(np.arange(len(betas)+1)-.5,minor=True)
            a.set_yticks(np.arange(len(levels)+1)-.5,minor=True)
            a.set_title(m+('    /    Time relative to fastest β' if row else '    /    Block error rate'),loc='left',weight='bold',fontsize=12,pad=10,color=NAVY)
            a.tick_params(which='both',length=0,pad=6)
            a.grid(which='minor',color='white',lw=.75)
            a.spines[:].set_visible(False)
            if col==0:a.set_ylabel('Reads',labelpad=10)
            if row:a.set_xlabel('Assumed insertion share β',labelpad=8)
    fig.text(.036,.046,'Orange outlines mark the fewest failures, with ties decided by total time. The same selection appears in both panels for each decoder.',color=TEXT)
    fig.text(.036,.019,'Darker cells indicate more failures or longer times. Time ratios use each row’s fastest β as 1.00. A single error changes a nine-block estimate by 11.1 points.',color=TEXT,fontsize=9.5)
    fig.savefig(ROOT/'depths.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    data=read('summary.csv')
    main(data)
    if (ROOT/'winners.csv').exists():depths(data)
