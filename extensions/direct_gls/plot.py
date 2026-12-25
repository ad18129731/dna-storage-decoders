"""Single-panel comparison showing failures and the cost of retries."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter,MaxNLocator

root=Path(__file__).parent
rows=[r for r in csv.DictReader((root/'summary.csv').open()) if r['upper95']]
assert len(rows)==16
names={'Ridge':'Ridge','GLS':'Iterative GLS','Base GLS':'Per-base GLS','Shared GLS':'Shared GLS'}
ink='#162D43'
slate='#475E73'
teal='#007E76'
blue='#3F6799'
gold='#DB9327'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
                     'xtick.color':slate,'ytick.color':slate})
fig=plt.figure(figsize=(14,8.6))
label=fig.add_axes([.03,.148,.22,.683])
error=fig.add_axes([.273,.148,.225,.683])
time=fig.add_axes([.617,.148,.314,.683])
for ax in [label,error,time]:
    ax.set_ylim(18.65,-.65)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.set_yticks([])
    for y in [4,9,14]:ax.axhline(y,color='#ccd8dd',lw=.9)
    ax.set_axisbelow(True)
label.set_xlim(0,1)
label.set_xticks([])
error.set_xlim(0,1)
error.set_xticks(np.arange(6)*.2)
error.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
time.set_xlim(0,max(float(r['total_s']) for r in rows)*1.035)
time.xaxis.set_major_locator(MaxNLocator(6))
for ax in [error,time]:ax.grid(axis='x',color='#e6ebee',lw=.8)
for ax,text in [(label,'Reads   /   α           Estimator'),(error,'Block error rate'),(time,'Total decoder time (seconds)')]:
    ax.set_title(text,loc='left',pad=11,fontsize=11,fontweight='bold')
for j,r in enumerate(rows):
    y=j+j//4
    if j%4==0:label.text(0,y+1.5,f"{r['r']}   /   {float(r['alpha']):.2f}",va='center',weight='bold')
    label.text(.46,y,names[r['method']],va='center',color=slate)
    rate=float(r['bler'])
    error.plot([float(r['lower95']),float(r['upper95'])],[y,y],color='#85A8BC',lw=2.5,solid_capstyle='round')
    error.scatter(rate,y,s=52,color=ink,edgecolors='white',linewidth=.7,clip_on=False,zorder=5)
    error.text(1.03,y,f"{int(r['failures'])}/24  ({rate:.1%})",va='center',fontsize=9.6)
    offset=0.
    total=float(r['total_s'])
    for dt,color in [(float(r['first_prep_s']),gold),
                     (float(r['first_s'])-float(r['first_prep_s']),blue),
                     (float(r['retry_s']),teal)]:
        time.barh(y,dt,left=offset,height=.56,color=color)
        offset+=dt
    time.text(total+time.get_xlim()[1]*.014,y,f'{total:.1f}',va='center',fontsize=9.6)
fig.text(.03,.94,'D-AGP with direct and iterative composition estimates',fontsize=19,weight='bold')
fig.text(.03,.89,'24 matched blocks per setting    •    LDPC posterior feedback    •    97th-percentile screening    •    Up to 20 rounds',color=slate,fontsize=11)
fig.legend(handles=[Patch(color=c,label=t) for c,t in [(gold,'First-round preparation and screening'),(blue,'Rest of first round'),(teal,'All retries')]],
           ncol=3,loc='lower left',bbox_to_anchor=(.022,.05),frameon=False,handlelength=1.2)
fig.text(.03,.026,'Whiskers show pointwise 95% exact binomial intervals. Times include failures. Offline calibration and data generation are excluded.',fontsize=9.5,color=slate)
fig.savefig(root/'comparison.png',dpi=160)
