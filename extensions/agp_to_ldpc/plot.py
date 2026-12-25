"""Draw the matched experiment and the exploratory low-error checks."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

ink='#132E43'
muted='#506477'
orange='#BD571F'
blue='#24689A'
green='#007E72'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
                     'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':muted})
fig=plt.figure(figsize=(12.6,5.9))
left=fig.add_axes([.085,.24,.375,.49])
right=fig.add_axes([.574,.24,.375,.49])
for ax in (left,right):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.grid(axis='y',color='#DFE6EC',linewidth=.9)
    ax.set_axisbelow(True)
fig.text(.035,.91,'Can the LDPC decoder use AGP probabilities directly?',fontsize=18,weight='bold')
fig.text(.035,.849,'Ridge estimator    •    2,048 symbols per block    •    20 LDPC iterations at most    •    No feedback',color=muted,fontsize=11)
fig.text(.035,.77,'Mean symbol errors on the 96 matched blocks',fontsize=12,weight='bold')
fig.text(.542,.77,'Block error rate at lower error scales',fontsize=12,weight='bold')
rows={x['method']:x for x in read('summary.csv') if x['alpha']=='all'}
for key,c,offset,lab in [('Ridge',orange,-.165,'Direct to LDPC'),('Ridge + APP',blue,.165,'With APP')]:
    v=[float(rows[key][k]) for k in ['mean_before','mean_errors']]
    bars=left.bar(np.arange(2)+offset,v,.30,color=c,label=lab)
    left.bar_label(bars,labels=[f'{u:,.1f}' for u in v],padding=4,fontsize=10,weight='bold',color=c)
left.set_xticks([0,1],['Before LDPC','After LDPC'])
left.set_ylim(0,2270)
left.set_yticks([0,512,1024,1536,2048],['0','512','1,024','1,536','2,048'])
left.legend(loc='upper center',bbox_to_anchor=(.5,-.115),frameon=False,ncol=2)
rows=read('low_summary.csv')
for depth,c,mark in [('50',orange,'s'),('100',green,'o')]:
    sub=[u for u in rows if u['r']==depth]
    x,y,lo,hi=[np.array([float(u[k]) for u in sub]) for k in ('alpha','bler','lower95','upper95')]
    right.errorbar(x,y,yerr=np.array([y-lo,hi-y]),fmt=mark+'-',color=c,lw=1.9,ms=6,
                   label=depth+' reads',elinewidth=1.2,capsize=3,markeredgecolor='white',markeredgewidth=.6)
right.set_ylim(-.045,1.065)
right.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
right.set_xticks(np.arange(5)*.05)
right.set_xlabel('Error scale α',labelpad=8)
right.legend(loc='upper left',bbox_to_anchor=(.15,.85),frameon=False)
fig.text(.035,.045,'The low-error sweep used direct ridge with 24 blocks per setting. Whiskers show 95% exact binomial intervals.',color=muted,fontsize=9.7)
fig.savefig(root/'comparison.png',dpi=165)
