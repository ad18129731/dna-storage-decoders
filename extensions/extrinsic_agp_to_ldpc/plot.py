"""Read the paired results without importing the native decoder."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parent
old=root.parent/'damped_agp_to_ldpc'
ink='#162F42'
muted='#4B6577'
teal='#007869'
orange='#B84B21'
slate='#7790A5'


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def overall(path):
    return [x for x in read(path/'trace.csv') if x['method']=='Ridge' and x['alpha']=='all']


def main():
    data=read(root/'comparison.csv')
    cells=[b for b in data if b['cohort']=='low' and b['alpha']!='all' and int(b['continuous_n'])==24]
    assert len(cells)==4
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
                         'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':muted})
    fig=plt.figure(figsize=(13.1,6.5))
    a=fig.add_axes([.073,.245,.391,.455])
    b=fig.add_axes([.561,.245,.395,.455])
    for ax in [a,b]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#DBE5EB',lw=.8)
    for name,color,where in [('Posterior',orange,old),('Extrinsic',teal,root)]:
        records=overall(where)
        assert len(records)==20 and all(int(z['active'])==96 for z in records)
        x=np.arange(1,21)
        y=[float(z['input_confidence']) for z in records]
        a.plot(x,y,color=color,marker='o',ms=4.9,mec='white',mew=.7,lw=2.4,label=name)
        a.text(19.95,y[-1]+(.077 if name=='Extrinsic' else -.11),
               f'{y[-1]:.2%}',ha='right',color=color,fontweight='bold')
    a.set_xticks([1,5,10,15,20])
    a.set_xlim(.8,20.3)
    a.set_ylim(0,1.04)
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    a.set_xlabel('LDPC round',labelpad=10)
    a.legend(loc='upper left',frameon=False,bbox_to_anchor=(.01,.98),handlelength=2)
    xx=np.arange(len(cells))
    for j,(m,color,label) in enumerate([('posterior',orange,'Posterior'),('extrinsic',teal,'Extrinsic'),
                                        ('continuous',slate,'Continuous LDPC')]):
        counts=[int(z[m+'_failures']) for z in cells]
        bars=b.bar(xx+(j-1)*.254,counts,width=.235,label=label,color=color)
        b.bar_label(bars,fontsize=10,color=color,padding=3,weight='bold')
    b.set_xticks(xx,[f"{z['r']} reads\nα = {float(z['alpha']):.2f}" for z in cells])
    b.set_ylim(0,25)
    b.set_yticks([0,6,12,18,24])
    b.legend(loc='upper left',bbox_to_anchor=(0,1.02),frameon=False,handlelength=1.2)
    fig.text(.034,.917,'Damped LDPC feedback with APP removed',fontsize=19,weight='bold')
    fig.text(.034,.856,'Ridge estimates    •    0.5 geometric damping    •    Up to 20 rounds of 20 iterations    •    Matched blocks',fontsize=11,color=muted)
    fig.text(.034,.762,'Mean confidence at the LDPC input',fontsize=12.5,weight='bold')
    fig.text(.524,.762,'Failed blocks out of 24 at lower error scales',fontsize=12.5,weight='bold')
    results=next(z for z in data if z['cohort']=='main' and z['alpha']=='all' and z['method']=='Ridge')
    pct=[float(results[m+'_accuracy']) for m in ['posterior','extrinsic']]
    fig.text(.034,.105,'Across the 96 main blocks, confidence is the probability assigned to the',fontsize=9.8,color=muted)
    fig.text(.034,.068,f'top symbol. Final accuracy was {pct[0]:.2%} with posterior and {pct[1]:.2%} with extrinsic feedback.',fontsize=9.8,color=muted)
    fig.text(.524,.105,'The four settings shown have a matched 400-iteration LDPC control.',fontsize=9.8,color=muted)
    fig.text(.524,.068,'Continuous LDPC keeps its check messages and never restarts.',fontsize=9.8,color=muted)
    fig.savefig(root/'comparison.png',dpi=175)


if __name__=='__main__':main()
