"""Render vector figures using actual alpha positions, without interpolation or fitted values."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np

out=Path('results')
s=pd.read_csv(out/'summary.csv')
pairs=pd.read_csv(out/'paired.csv')
summ=s[s.alpha=='pooled'].set_index('method')
s=s[s.alpha!='pooled'].copy()
s.alpha=s.alpha.astype(float)
alpha=sorted(s.alpha.unique())
n=int(s.n.iloc[0])
styles={'Full':('Full APP','#203d66','o','-'),'Damped':('Damped full APP','#087768','^','--'),
        'AGP':('D-AGP','#bd4514','s','-.')}
plt.rcParams.update({'font.size':10,'text.color':'#132f48','xtick.color':'#30455b','ytick.color':'#30455b',
                     'axes.edgecolor':'#587084','axes.labelcolor':'#18364f','svg.fonttype':'none',
                     'pdf.fonttype':42,'lines.linewidth':1.6})

def panel(ax,key,title):
    for j,(m,(label,color,marker,line)) in enumerate(styles.items()):
        g=s[s.method==m].sort_values('alpha')
        x=g.alpha.to_numpy()
        y=g[key].to_numpy()
        dx=(j-1)*.0035
        if key=='bler':
            lo=g.bler_lo.to_numpy()
            hi=g.bler_hi.to_numpy()
            ax.set_yscale('log')
            # Break the curve at zero. Show only the interval upper limit at these cells.
            ok=y>0
            ax.plot(x+dx,np.where(ok,y,np.nan),ls=line,color=color)
            ax.errorbar(x[ok]+dx,y[ok],yerr=[y[ok]-lo[ok],hi[ok]-y[ok]],ls='none',
                        color=color,elinewidth=1,capsize=2.5)
            ax.scatter(x[~ok]+dx,hi[~ok],marker='v',s=48,c=color,zorder=5)
            ax.plot(x[ok]+dx,y[ok],ls='none',marker=marker,mec=color,mfc='white',mew=1.5,ms=6)
            ax.set_ylim(min(.002, .75*s.loc[s.bler>0,"bler_lo"].min()),1.28)
            ax.minorticks_on()
        elif key=='mean_s':
            ax.plot(x+dx,y,color=color,ls=line)
            ax.errorbar(x+dx,y,yerr=[y-g.time_lo.to_numpy(),g.time_hi.to_numpy()-y],ls='none',
                        marker=marker,mfc='white',ms=6,mew=1.5,elinewidth=1,capsize=2.5,color=color)
        else:
            ax.plot(x,y,ls=line,color=color,marker=marker,mfc='white',ms=6,mew=1.5)
    if key!='bler':
        ax.set_ylim(0, 1.1 * s['time_hi' if key=='mean_s' else key].max())
    ax.set_xlim(alpha[0]-.017,alpha[-1]+.017)
    ax.set_xticks(alpha,[f'{x:.2f}' for x in alpha])
    ax.set_xlabel('Error scale α')
    ax.set_ylabel(dict(bler='Block error rate',mean_s='Mean seconds per block',
                       rounds='Mean number of rounds',goodput='Correct payload bits per second')[key])
    ax.set_title(title,weight='bold',loc='left',pad=12,fontsize=12)
    ax.set_axisbelow(True)
    ax.grid(True,lw=.7,ls=(0,(4,3)),color='#c2ccd5')
    ax.grid(True,which='minor',axis='y',lw=.4,ls=':',color='#ccd5dd')

def legend(fig,y=.85):
    handles=[plt.Line2D([],[],label=name,color=c,marker=mk,ls=ls,mfc='white',mew=1.4,ms=6)
             for name,c,mk,ls in styles.values()]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,y),ncol=3,frameon=False)

def page(title,items,notes):
    fig,axes=plt.subplots(1,2,figsize=(12.6,6.25))
    fig.subplots_adjust(left=.081,right=.97,top=.727,bottom=.24,wspace=.24)
    fig.text(.055,.914,title,weight='bold',fontsize=19)
    fig.text(.055,.858,f'CH-1    /    100 reads    /    256 recipes    /    GF(256) LDPC    /    N = 2,048, M = 768    /    {n} paired blocks per error scale',fontsize=11)
    legend(fig,.798)
    for ax,(key,heading) in zip(axes,items):
        panel(ax,key,heading)
    for j,line in enumerate(notes):
        fig.text(.055,.107-j*.036,line,fontsize=9.5)
    return fig

primary=[('bler','A    Final block error rate'),('mean_s','B    Total decoding time')]
notes=['Vertical bars show pointwise 95% intervals. A downward triangle marks the upper limit when zero errors were observed.',
       'BLER uses exact binomial intervals. Time uses paired block bootstrap intervals. Markers are offset horizontally to show ties.',
       'All methods allow 20 rounds of up to 20 LDPC iterations. Time includes online preparation, APP and LDPC, including failed blocks.']
with PdfPages(out/'waterfall.pdf') as pdf:
    f=page('Decoding through the waterfall region',primary,notes)
    pdf.savefig(f)
    f.savefig(out/'waterfall.png',dpi=185)
    f.savefig(out/'waterfall.svg')
    plt.close(f)
    f=page('Convergence and useful throughput',[('rounds','C    Decoding rounds per block'),('goodput','D    Payload recovered per second')],
           ['Goodput counts 10,240 information bits for each exactly recovered block and charges the time spent on every attempt.',
            'Both damped methods assign weight 0.5 to the latest LDPC extrinsic message in log space. The first round is identical for both full decoders.',
            'Online times are sums of measured stages. Each full decoder is charged its entire shared first round.'])
    pdf.savefig(f)
    f.savefig(out/'throughput.png',dpi=165)
    plt.close(f)
for key,title in primary:
    f,ax=plt.subplots(figsize=(7.2,5))
    f.subplots_adjust(left=.15,right=.96,top=.805,bottom=.21)
    panel(ax,key,title[5:])
    legend(f,.945)
    f.text(.08,.046,'95% exact intervals. Downward triangles mark zero-error upper limits.' if key=='bler' else '95% paired block bootstrap intervals. Includes retries and LDPC.',fontsize=9.4)
    f.savefig(out/(key+'.pdf'))
    f.savefig(out/(key+'.svg'))
    f.savefig(out/(key+'.png'),dpi=185)
    plt.close(f)
