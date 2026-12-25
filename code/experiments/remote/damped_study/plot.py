"""Recreate the comparison and independent sensitivity panels."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
from pathlib import Path
import numpy as np
import pandas as pd

out=Path('results')
s=pd.read_csv(out/'summary.csv')
s=s[s.alpha!='pooled'].copy()
s.alpha=s.alpha.astype(float)
assert len(s)==66
plt.rcParams.update({'font.size':10,'axes.labelcolor':'#20364a','text.color':'#17324b','xtick.color':'#344b5e',
                     'ytick.color':'#344b5e','axes.edgecolor':'#a2b0bb','axes.spines.top':False,'axes.spines.right':False,
                     'svg.fonttype':'none'})
colors=['#22496e','#00786b','#c34b1b']
names=['Full APP','GD-64','AGP']
modes=['full','gd64','agp']
marks=['o','^','s']
lines=['-','-.','--']
x=np.arange(6)
alphas=sorted(s.alpha.unique())
def grid(ax,title):
    ax.set_title(title,fontsize=12,loc='left',weight='bold',pad=10)
    ax.set_xticks(x,[f'{a:.2f}' for a in alphas])
    ax.set_xlabel('Error scale α')
    ax.set_axisbelow(True)
    ax.grid(axis='y',ls=':',color='#b9c5d2')
    ax.set_xlim(-.42,5.42)
def save(fig,file):
    for ext in ['png','svg']:
        fig.savefig(out/(file+'.'+ext),dpi=175)
    plt.close(fig)

f,axes=plt.subplots(2,2,figsize=(12,8.5))
f.subplots_adjust(left=.084,right=.97,top=.82,bottom=.132,wspace=.2,hspace=.49)
f.text(.055,.933,'LDPC feedback and decoding cost',fontsize=19,weight='bold')
f.text(.055,.89,'72 matched blocks   /   12 per error scale   /   CH-1   /   100 reads   /   GF(256) LDPC   /   Up to four rounds',fontsize=11)
for col,w in enumerate([1.,.5]):
    title='Undamped' if col==0 else 'Damped  (λ = 0.5)'
    for i,m in enumerate(modes):
        g=s[(s.section=='matched')&(s.method==f'{m}_{w}')].sort_values('alpha')
        a,b=axes[:,col]
        a.plot(x,g.bler,color=colors[i],ls=lines[i],lw=1.7)
        a.plot(x+(i-1)*.07,g.bler,ls='none',color=colors[i],mfc='white',mew=1.6,marker=marks[i],ms=6)
        b.plot(x,g.seconds,color=colors[i],ls=lines[i],marker=marks[i],mfc='white',mew=1.5,lw=1.7,ms=6,label=names[i])
    grid(a,title+'   /   Final BLER')
    grid(b,title+'   /   Seconds per block')
    a.set_ylim(-.04,1.04)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    b.set_ylim(0,s[s.section=='matched'].seconds.max()*1.12)
f.legend(*axes[1,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.97,.975),ncol=3,frameon=False)
f.text(.055,.054,'Each column uses the same blocks. BLER markers are offset to show ties. The horizontal axis lists tested conditions at equal spacing.',fontsize=9.5)
f.text(.055,.028,'Times include all attempts, online preparation and LDPC. Damped and undamped versions share their identical first round.',fontsize=9.5)
save(f,'matched')

f,axs=plt.subplots(1,2,figsize=(12,5.7))
f.subplots_adjust(left=.078,right=.963,top=.75,bottom=.245,wspace=.27)
f.text(.055,.92,'D-AGP reliability and damping strength',fontsize=19,weight='bold')
f.text(.055,.856,'Left   /   Fresh data, 30 blocks per scale                                        Right   /   Previous 36 blocks replayed at each weight',fontsize=10.5)
v=s[s.section=='validation'].sort_values('alpha')
a=axs[0]
grid(a,'Final BLER with λ = 0.5')
a.errorbar(x,v.bler,yerr=[v.bler-v.lo,v.hi-v.bler],fmt='o',color=colors[-1],mfc='white',capsize=5,lw=1.8,mew=1.7)
a.set_ylim(-.04,min(1.1,max(.3,v.hi.max()+.08)))
a.yaxis.set_major_formatter(PercentFormatter(1))
for j,r in enumerate(v.itertuples()):
    a.text(j,r.hi+.02,f'{r.errors}/{r.n}',ha='center',fontsize=9)
b=axs[1]
t=pd.read_csv(out/'summary.csv')
t=t[(t.section=='sweep')&(t.alpha=='pooled')].sort_values('method')
b.set_title('Mean seconds per block',loc='left',pad=10,weight='bold',fontsize=12)
bars=b.bar(np.arange(4),t.seconds,color=[colors[0],colors[2],colors[0],colors[0]],width=.62)
b.set_xticks(np.arange(4),['0.25','0.50','0.75','1.00'])
b.set_ylim(0,t.seconds.max()*1.24)
b.set_xlabel('Weight on new feedback λ')
b.bar_label(bars,labels=[f'{r.seconds:.2f} s\n{r.errors}/{r.n} failed' for r in t.itertuples()],padding=4,fontsize=9)
f.text(.055,.105,'Intervals are pointwise exact 95% binomial limits. The fresh sample includes the 72 matched blocks and 108 additional D-AGP blocks.',fontsize=9.5)
f.text(.055,.06,'The sweep uses the earlier exploratory sample. A weight of 1.00 passes through the latest LDPC feedback without damping.',fontsize=9.5)
save(f,'validation')

# All second-round comparisons are paired because the methods share round one.
h=pd.read_csv(out/'rounds.csv')
h=h[(h.stage=='matched')&(h.decoder=='agp')&(h['round']==2)]
d=h.pivot(index=['alpha','unit'],columns='method',values=['k','excluded','errors','parity','seconds','iterations'])
assert len(d)==37 and not d.isna().any().any()
d.to_csv(out/'round2.csv')
f,axs=plt.subplots(1,3,figsize=(12,4.9))
f.subplots_adjust(left=.065,right=.97,bottom=.216,top=.725,wspace=.34)
f.text(.055,.907,'What changes on the first retry?',fontsize=18,weight='bold')
f.text(.055,.826,'37 matched blocks needed a second AGP round. Each dot compares the two feedback rules on the same block.',fontsize=10.8)
for a,v,title in zip(axs,['k','excluded','iterations'],['Candidates per position','True symbols excluded','LDPC iterations']):
    x=d[v]['agp_1.0'].astype(float)
    y=d[v]['agp_0.5'].astype(float)
    limit=max(x.max(),y.max())*1.05
    a.set_title(title,loc='left',fontsize=11,weight='bold')
    if v=='excluded':
        a.set_yscale('symlog',linthresh=1)
        a.set_xscale('symlog',linthresh=1)
        a.set_xticks([0,1,10,100,1000],['0','1','10','100','1000'])
        a.set_yticks([0,1,10,100,1000],['0','1','10','100','1000'])
        limit=1300
    start=-.18 if v=='excluded' else -.035*limit
    a.set_xlim(start,limit)
    a.set_ylim(start,limit)
    a.plot([start,limit],[start,limit],ls='--',lw=1,color='#667784')
    a.scatter(x,y,s=32,alpha=.7,c=colors[2],edgecolors='white',linewidths=.4)
    a.set_xlabel('Original AGP')
    a.set_ylabel('Damped AGP')
    a.set_axisbelow(True)
    a.grid(color='#c5d2db',ls=':')
    print(v, x.mean(),y.mean(),int((y<x).sum()),int((y==x).sum()))
f.text(.055,.048,'Dashed lines mark equality. The middle panel uses logarithmic scaling above one exclusion per block. Repeated points may overlap.',fontsize=9.6)
save(f,'retry')
