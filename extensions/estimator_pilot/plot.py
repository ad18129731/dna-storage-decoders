"""Plot measured error rates and total elapsed decoder time by stage."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter,MaxNLocator

root=Path(__file__).resolve().parent
rows=[r for r in csv.DictReader((root/'summary.csv').open()) if r['upper95']]
assert len(rows)==12
ink='#142C40'
slate='#496174'
teal='#007C74'
blue='#39689A'
gold='#D89027'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
                     'xtick.color':slate,'ytick.color':slate})
fig=plt.figure(figsize=(13.8,7.7))
left=fig.add_axes([.035,.17,.208,.666])
error=fig.add_axes([.26,.17,.263,.666])
time=fig.add_axes([.65,.17,.29,.666])
for ax in (left,error,time):
    ax.set_ylim(14.1,-.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8)
    ax.set_yticks([])
    for y in (3.0,7.0,11.0):ax.axhline(y,color='#dfe7ea',lw=.9)
    ax.set_axisbelow(True)
left.set_xlim(0,1)
left.set_xticks([])
error.set_xlim(0,1)
error.set_xticks(np.arange(6)/5)
error.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
time.set_xlim(0,max(float(r['total_s']) for r in rows)*1.06)
time.xaxis.set_major_locator(MaxNLocator(5))
for ax in (error,time):ax.grid(axis='x',color='#e6ebee',lw=.8)
for ax,label in [(left,'Reads   /   α                Estimator'),(error,'Block error rate'),(time,'Total decoder time (seconds)')]:
    ax.set_title(label,loc='left',pad=10,fontsize=11,fontweight='bold')
for j,r in enumerate(rows):
    y=j+j//3
    if j%3==0:
        left.text(0,y+1,f"{r['r']}   /   {float(r['alpha']):.2f}",va='center',weight='bold')
    left.text(.57,y,r['method'],va='center',color=slate)
    rate=float(r['bler'])
    lo,hi=float(r['lower95']),float(r['upper95'])
    error.plot([lo,hi],[y,y],color='#85A8BC',lw=2.6,solid_capstyle='round')
    error.scatter(rate,y,s=52,color=ink,edgecolors='white',linewidth=.7,clip_on=False,zorder=5)
    error.text(1.025,y,f"{int(r['failures']):2d}/24  ({rate:.1%})",va='center',fontsize=9.6)
    offset=0
    total=float(r['total_s'])
    for amount,color in [(float(r['prep_s']),gold),(float(r['app_s']),blue),
                         (total-float(r['prep_s'])-float(r['app_s']),teal)]:
        time.barh(y,amount,left=offset,height=.56,color=color)
        offset+=amount
    time.text(total+time.get_xlim()[1]*.018,y,f'{total:.1f}',va='center',fontsize=9.6)
fig.text(.035,.945,'D-AGP with three composition estimators',fontsize=19,weight='bold')
fig.text(.035,.895,'24 matched blocks per setting    •    Posterior feedback    •    97th-percentile screening    •    Up to 20 rounds',color=slate,fontsize=11)
fig.legend(handles=[Patch(color=c,label=s) for c,s in [(gold,'Preparation and screening'),(blue,'APP'),(teal,'LDPC, feedback and overhead')]],
           ncol=3,loc='lower left',bbox_to_anchor=(.026,.058),frameon=False,handlelength=1.2)
fig.text(.035,.032,'Whiskers show pointwise 95% exact binomial intervals. Times include all retries and failed blocks. Offline calibration is excluded.',fontsize=9.5,color=slate)
fig.savefig(root/'comparison.png',dpi=175)
