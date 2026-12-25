import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
s=pd.read_csv('summary.csv')
assert len(s)==28 and s[s.alpha=='all'].n.eq(36).all()
plt.rcParams.update({'font.size':10,'text.color':'#18334a','axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#9baab7','xtick.color':'#344b5e','ytick.color':'#344b5e'})
fig,axs=plt.subplots(1,2,figsize=(12.5,5.4))
fig.subplots_adjust(left=.065,right=.976,bottom=.22,top=.71,wspace=.20)
fig.text(.05,.91,'Iterative AGP with three retry rules',weight='bold',fontsize=19)
fig.text(.05,.85,'CH-1    /    100 reads    /    GF(256) LDPC    /    Six matched blocks per error scale    /    Up to four rounds',fontsize=11)
labels = [('agp','Original AGP','#1e446a','o'),('min8','Minimum 8','#00775e','s'),('damped','Damping','#bd510c','^'),('expand','Expansion','#7351a0','D')]
x = np.arange(6)
for j,(method,name,col,mk) in enumerate(labels):
    g=s[(s.alpha!='all')&(s.method==method)]
    axs[0].plot(x+(j-1.5)*.13,g.bler,ls='none',label=name,marker=mk,ms=7,mfc='white',mew=1.8,color=col)
    axs[1].bar(x+(j-1.5)*.195,g.seconds,width=.185,color=col)
for ax,title in zip(axs,['Final block error rate','Mean decoding time in seconds per block']):
    ax.set_axisbelow(True)
    ax.set_title(title,loc='left',fontsize=12,pad=12,weight='bold')
    ax.set_xlabel('Error scale α',labelpad=7)
    ax.set_xticks(x,[f'{float(v):.2f}' for v in g.alpha])
    ax.set_xlim(-.52,5.52)
    ax.grid(axis='y',ls=':',color='#b8c5d0')
axs[0].set_ylim(-.055,1.04)
axs[0].set_yticks(np.arange(7)/6,[f'{v:.1%}' if v not in (0,.5,1) else f'{v:.0%}' for v in np.arange(7)/6])
fig.legend(*axs[0].get_legend_handles_labels(),ncol=4,frameon=False,loc='upper right',bbox_to_anchor=(.99,.98),columnspacing=1,handletextpad=.35)
fig.text(.05,.063,'All policies share the first round. Timing includes preprocessing, APP, LDPC and all retries. Each block error changes the rate by 16.7 percentage points.',fontsize=10)
fig.savefig('comparison.png',dpi=165)
fig.savefig('comparison.svg')
