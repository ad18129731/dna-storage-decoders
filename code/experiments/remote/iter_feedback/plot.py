"""Plot all four rounds' combined cost and final error rates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d = pd.read_csv('summary.csv')
assert len(d)==21 and d.iloc[:-3].n.eq(6).all()
d=d[d.alpha!='all'].copy()
d.alpha=d.alpha.astype(float)
plt.rcParams.update({'font.size':10,'text.color':'#142d41','axes.labelcolor':'#142d41','axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#7c90a1','xtick.color':'#32465a','ytick.color':'#32465a'})
fig,axs=plt.subplots(1,2,figsize=(12.2,5.3))
fig.subplots_adjust(left=.072,right=.98,bottom=.23,top=.73,wspace=.22)
fig.text(.055,.912,'Iterative decoding with LDPC feedback',fontsize=18,weight='bold')
fig.text(.055,.845,'CH-1   /   100 reads   /   GF(256) LDPC   /   2,048 symbols per block   /   Six paired blocks per error scale',fontsize=11)
for j,(m,name,col,marker,ls) in enumerate([('full','Full APP','#24456d','o','-'),('gd64','GD-64','#007b72','^','-.'),('agp','AGP','#bd4717','s','--')]):
    g=d[d.method==m]
    for i,(ax,y) in enumerate(zip(axs,[g.bler,g.seconds])):
        ax.plot(g.alpha,y,color=col,ls=ls,lw=2,marker=marker if i else None,mfc='white',mew=1.6,ms=6,label=name)
        if i==0:
            ax.plot(g.alpha+.006*(j-1),y,ls='',marker=marker,mfc='white',mew=1.6,ms=6,color=col)
for ax,title in zip(axs,['Final block error rate','Mean seconds per block']):
    ax.set_title(title,loc='left',fontsize=12,pad=11,weight='bold')
    ax.set_xlabel('Error scale α',labelpad=6)
    ax.set_axisbelow(True)
    ax.grid(True,color='#c5d2db',linestyle=':',alpha=.95)
    ax.set_xticks(g.alpha,[f'{v:.2f}' for v in g.alpha])
    ax.set_xlim(.77,1.224)
axs[0].set_yticks(np.arange(7)/6,[f'{v:.1%}' if v not in (0,.5,1) else f'{v:.0%}' for v in np.arange(7)/6])
axs[0].set_ylim(-.05,1.05)
axs[1].set_ylim(bottom=0)
fig.legend(*axs[1].get_legend_handles_labels(),ncol=3,loc='upper right',bbox_to_anchor=(.99,.97),frameon=False)
fig.text(.055,.075,'Each decoder stays active for up to four rounds. Times include preprocessing, APP, LDPC and all retries, including failed blocks.',fontsize=10)
fig.text(.055,.031,'BLER markers are offset to reveal ties. One failed block changes the measured rate by 16.7 percentage points.',fontsize=10)
fig.savefig('comparison.png',dpi=170)
fig.savefig('comparison.svg')
