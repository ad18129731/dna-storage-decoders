"""Calibration of the LDPC inputs across damped rounds."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

root=Path(__file__).resolve().parent
ink='#152E43'
muted='#51667B'
teal='#007768'
orange='#BA501E'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'xtick.color':muted,'ytick.color':muted})
with (root/'trace.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['alpha']=='all' and r['method']=='Ridge']
assert len(rows)==20 and all(int(r['active'])==96 for r in rows)
fig=plt.figure(figsize=(10.6,5.35))
ax=fig.add_axes([.087,.22,.713,.53])
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=8)
ax.grid(axis='y',color='#E0E8EE')
ax.set_axisbelow(True)
ax.set_xlim(.8,20.25)
ax.set_xticks([1,5,10,15,20])
ax.set_ylim(0,1.055)
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.set_xlabel('LDPC round',color=muted,labelpad=8)
x=np.arange(1,21)
for key,label,color in [('input_confidence','Mean confidence',orange),('input_accuracy','Actual accuracy',teal)]:
    y=np.array([float(r[key]) for r in rows])
    ax.plot(x,y,color=color,lw=2.6,marker='o',ms=4.7,mec='white',mew=.65)
    height=.95 if key=='input_confidence' else .12
    ax.text(20.64,height,label,color=color,weight='bold',fontsize=10,va='center')
    ax.text(20.64,height-.092,f'{y[-1]:.2%}',color=color,fontsize=11,va='center')
fig.text(.041,.90,'Repeated feedback raises confidence while accuracy stays low',fontsize=16.6,weight='bold')
fig.text(.041,.815,'Ridge estimates sent directly to LDPC    •    96 matched blocks    •    0.5 geometric damping    •    No APP',color=muted,fontsize=10.8)
fig.text(.041,.044,'Confidence is the mean probability of the top-ranked symbol at the LDPC input. Accuracy is how often that symbol is correct.',fontsize=9.6,color=muted)
fig.savefig(root/'confidence.png',dpi=165)
