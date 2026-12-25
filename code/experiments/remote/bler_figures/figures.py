"""Render measured values only. A linear segment near zero preserves zero-error cells."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,NullLocator
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from summarize import summarize
from pathlib import Path
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.edgecolor':'#38495b',
                     'axes.labelcolor':'#213449','text.color':'#162d46','xtick.color':'#33465b',
                     'ytick.color':'#33465b','pdf.fonttype':42,'svg.fonttype':'none'})
styles = {'full':('Full APP','#1e436e','o','-'),'agp':('AGP','#c14d13','s','--'),
          'gd64':('GD-64','#007f72','^','-.')}
t = summarize()
assert t.n.nunique()==1 and len(t)==18
n = int(t.n.iloc[0])
w = pd.read_csv('word_times.csv')
assert w.groupby(['r','method']).size().eq(6).all()
u = w.groupby(['r','method']).seconds.agg(['mean','min','max']).reset_index()
u.to_csv('depth_summary.csv',index=False)
def plot(ax,key,title):
    error = key in ('first','final')
    word = key=='word'
    for j,(mode,(name,col,mk,ls)) in enumerate(styles.items()):
        data = (u if word else t).query('method==@mode')
        x = data.r if word else data.alpha
        y = data['mean' if word else key+'_bler' if error else 'seconds']
        ax.plot(x,y,ls,color=col,lw=1.65)
        ax.plot(x+((j-1)*.006 if error else 0),y,marker=mk,mec=col,mfc='white',mew=1.6,
                ms=6.2,ls='none',zorder=4)
    ax.set_title(title,loc='left',weight='bold',fontsize=12,pad=12)
    ax.set_axisbelow(True)
    ax.grid(True,color='#bdc9d4',lw=.65,ls=(0,(4,3)))
    ax.set_xlabel('Read depth, r' if word else 'Error scale, α',labelpad=6)
    ticks = sorted(x.unique())
    ax.set_xticks(ticks,[str(v) if word else f'{v:.2f}' for v in ticks])
    ax.set_xlim((44,156) if word else (.774,1.226))
    if error:
        ax.set_ylabel('Block error rate')
        ax.set_yscale('symlog',linthresh=1/n,linscale=.25)
        ax.set_ylim(-.04,1.23)
        pos = [0,1/n,2/n,3/n,4/n,1]
        ax.set_yticks(pos,['0',f'{1/n:.3f}',f'{2/n:.3f}',f'{3/n:.2f}',f'{4/n:.3f}','1'])
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.set_ylabel('Seconds per inner word' if word else 'Seconds per LDPC block')
        ax.set_ylim(bottom=0)
        ax.margins(y=.13)
panels = [('first','A    BLER after one decoding round'),('final','B    BLER after up to four rounds'),
          ('word','C    Inner decoding time at α = 1.00'),('block','D    Total decoding time including retries')]
handles = [Line2D([],[],color=col,ls=ls,marker=mk,mfc='white',mew=1.6,label=name)
           for name,col,mk,ls in styles.values()]
fig,axs = plt.subplots(2,2,figsize=(12.4,8.9))
fig.subplots_adjust(left=.083,right=.975,top=.825,bottom=.148,wspace=.23,hspace=.49)
fig.text(.06,.944,'Block error rate and decoding time',fontsize=20,weight='bold')
fig.text(.06,.906,f'CH-1    /    w41    /    GF(256) LDPC    /    N = 2,048    /    M = 768    /    r = 100 for A, B and D    /    {n} paired blocks per α',fontsize=11)
fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.98,.97),frameon=False,ncol=3,fontsize=11)
for ax,(key,title) in zip(axs.flat,panels):
    plot(ax,key,title)
fig.text(.06,.069,'A–B   Markers are offset horizontally to show ties. The scale is logarithmic above 1/6 and linear down to zero. Lines guide the eye.',fontsize=9.5)
fig.text(.06,.043,'C   Six paired 128-symbol words per depth.     D   Mean online time, charging the measured full-decoder path for each fallback.',fontsize=9.5)
fig.savefig('comparison.png',dpi=190)
fig.savefig('comparison.svg')
for key,title in panels:
    single,ax = plt.subplots(figsize=(7.2,4.55))
    single.subplots_adjust(left=.14,bottom=.23,right=.968,top=.76)
    plot(ax,key,title[5:])
    single.legend(handles=handles,ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,.99))
    note = 'CH-1, α = 1.00. Six paired words per depth, including online preprocessing.' if key=='word' else f'CH-1, r = 100. {n} paired blocks per α. '
    if key in ('first','final'):
        note += 'Markers offset for ties. Log scale above 1/6.'
    if key=='block':
        note += 'Mean time includes full restarts.'
    single.text(.07,.044,note,fontsize=9.4)
    single.savefig(key+'.png',dpi=190)
    single.savefig(key+'.pdf')
    plt.close(single)
with PdfPages('comparison.pdf') as pdf:
    pdf.savefig(fig)
    fig2,axes=plt.subplots(1,2,figsize=(12.4,8.9))
    fig2.subplots_adjust(left=.08,right=.97,top=.82,bottom=.43,wspace=.21)
    fig2.text(.06,.939,'How much can six blocks tell us?',fontsize=20,weight='bold')
    fig2.text(.06,.892,'Vertical bars are exact 95% binomial intervals for each method and error scale. The horizontal offsets separate equal observations.',fontsize=10.5)
    for ax,key,title in zip(axes,['first','final'],['One round','Up to four rounds']):
        for j,(mode,(label,c,mk,ls)) in enumerate(styles.items()):
            d=t[t.method==mode]
            y=d[key+'_bler']
            ax.errorbar(d.alpha+(j-1)*.009,y,yerr=[y-d[key+'_lo'],d[key+'_hi']-y],color=c,
                        capsize=3,fmt=mk,ms=6,mfc='white',mew=1.5,lw=1.2)
        ax.set_xticks(sorted(t.alpha.unique()))
        ax.set_xlim(.77,1.23)
        ax.set_ylim(-.06,1.06)
        ax.set_xlabel('Error scale, α')
        ax.set_ylabel('Block error rate')
        ax.set_title(title,loc='left',weight='bold',pad=12)
        ax.grid(axis='y',ls=':',color='#bcc4cc')
    fig2.legend(handles=handles,loc='upper right',bbox_to_anchor=(.98,.97),frameon=False,ncol=3)
    for i,(head,body) in enumerate([
        ('Resolution','One failed block changes BLER by 0.167. With zero failures in six blocks, the two-sided 95% upper limit is 0.459.'),
        ('Stopping rule','Each round allows 20 LDPC iterations. After failed parity, GD-64 and AGP restart with full APP. Full APP uses feedback.'),
        ('Timing','Four workers processed paired blocks with one numerical thread each. The read-depth benchmark ran separately.'),
        ('Reference','Kaneko and Shibata, IEEE Access, 2026, Figs. 11 and 13–14. This pilot uses a four-round cap. The paper used 20.')]):
        fig2.text(.065,.302-i*.071,head,weight='bold',fontsize=11)
        fig2.text(.19,.302-i*.071,body,fontsize=10)
    pdf.savefig(fig2)
