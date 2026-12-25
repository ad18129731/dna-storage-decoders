"""Paired outcomes and total decoder runtimes at each true channel."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter,MaxNLocator
import numpy as np

root=Path(__file__).resolve().parent
ink='#142D42'
muted='#496479'
colors={'D-AGP':'#00776F','D-APP':'#B74A1C'}
profiles={'matched':'Matched channel','low20':'Rates 20% too low','high20':'Rates 20% too high',
          'equal_indels':'Equal insertion and deletion rates','symmetric_sub':'Symmetric substitutions'}
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'font.size':10,
                     'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted})


def main():
    with (root/'summary.csv').open() as stream:
        rows={(int(b['reads']),b['profile'],b['method']):b for b in csv.DictReader(stream)
              if b['reads']!='both'}
    assert len(rows)==20
    fig=plt.figure(figsize=(13.5,8.7),facecolor='white')
    fig.text(.04,.94,'How channel mismatch affects D-AGP and D-APP',weight='bold',fontsize=18.5)
    fig.text(.04,.898,'20 matched blocks per setting    •    Fixed CH-1 observations    •    Posterior feedback    •    0.5 damping',color=muted,fontsize=10.8)
    keys=[Line2D([0],[0],color=c,marker='o',lw=2,markersize=6,label=m) for m,c in colors.items()]
    fig.legend(handles=keys,loc='upper right',ncol=2,bbox_to_anchor=(.967,.964),frameon=False)
    maxt=max(float(b['total_s']) for b in rows.values())
    for r,y in ((50,.527),(100,.117)):
        alpha=float(rows[r,'matched','D-APP']['alpha'])
        fig.text(.04,y+.300,f'{r} reads, true α = {alpha:.2f}',fontsize=12,weight='bold')
        fig.text(.290,y+.300,'Block error rate',fontsize=11.5,weight='bold')
        fig.text(.586,y+.300,'Failures',fontsize=10.3,weight='bold')
        fig.text(.690,y+.300,'Total decoder time (s)',fontsize=11.5,weight='bold')
        label=fig.add_axes([.04,y,.221,.28])
        err=fig.add_axes([.29,y,.258,.28])
        time=fig.add_axes([.69,y,.241,.28])
        label.set_xlim(0,1)
        label.set_xticks([])
        for axis in (label,err,time):
            axis.spines[:].set_visible(False)
            axis.set_yticks([])
            axis.tick_params(length=0,pad=7)
            axis.set_ylim(4.53,-.53)
            axis.set_axisbelow(True)
            axis.grid(axis='x',color='#DFE8EC',lw=.8)
            axis.axhspan(-.51,.48,color='#EFF5F8',zorder=-2)
            for j in (1.5,2.5,3.5):
                axis.axhline(j,color='#E8EDF2',lw=.7,zorder=-1)
        err.set_xlim(0,1)
        err.set_xticks(np.arange(6)/5)
        err.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        time.set_xlim(0,maxt*1.05)
        time.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for j,(p,text) in enumerate(profiles.items()):
            label.text(0,j,text,va='center',weight='bold' if j==0 else 'normal',fontsize=10.5)
            for m,dy in [('D-AGP',-.18),('D-APP',.18)]:
                b=rows[r,p,m]
                yy=j+dy
                c=colors[m]
                err.plot([float(b['lower95']),float(b['upper95'])],[yy,yy],lw=1.8,
                         color=c,alpha=.63,solid_capstyle='round')
                err.scatter(float(b['bler']),yy,s=40,c=c,clip_on=False,zorder=3,ec='white',lw=.65)
                err.text(1.142,yy,f"{b['failures']}/{b['blocks']}",color=c,va='center',weight='bold',fontsize=9.1)
                value=float(b['total_s'])
                time.barh(yy,value,height=.247,color=c)
                time.text(value+maxt*.017,yy,f'{value:.1f}',color=c,va='center',fontsize=9.2)
    fig.text(.04,.043,'Whiskers give pointwise 95% exact binomial intervals. Times include failures and retries. Each profile uses the same transmitted blocks and reads.',color=muted,fontsize=9.5)
    fig.savefig(root/'comparison.png',dpi=165)


if __name__=='__main__':main()
