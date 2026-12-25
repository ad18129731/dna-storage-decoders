"""Visual comparison of the eight-point sweep and independent confirmation."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.lines import Line2D
import numpy as np

root=Path(__file__).resolve().parent
navy='#162E42'
muted='#496279'
colors=['#007E71','#3967AB','#B54520']
grid='#DFE7ED'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'font.size':10,
                     'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted})


def load(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))


def chart(rows,depth=None):
    pool=depth is None
    if pool:
        groups=[(50,'D-AGP'),(50,'D-APP'),(100,'D-AGP'),(100,'D-APP')]
        names=['50 reads, D-AGP','50 reads, D-APP','100 reads, D-AGP','100 reads, D-APP']
        lines=['all']
    else:
        groups=[(depth,'D-AGP'),(depth,'D-APP')]
        names=['D-AGP','D-APP']
        lines=sorted({b['alpha'] for b in rows if b['r']==str(depth) and b['alpha']!='all'},key=float)
    if pool:
        fig,axes=plt.subplots(2,4,figsize=(15,7.8),squeeze=False)
        fig.subplots_adjust(left=.068,right=.969,bottom=.165,top=.775,wspace=.29,hspace=.32)
    else:
        fig,axes=plt.subplots(2,2,figsize=(11.7,7.5),squeeze=False)
        fig.subplots_adjust(left=.089,right=.957,bottom=.17,top=.765,wspace=.19,hspace=.335)
    for j,((r,m),name) in enumerate(zip(groups,names)):
        axes[0,j].set_title(name,pad=12,loc='left',fontsize=12,fontweight='bold',color=navy)
        for k,metric in enumerate(('bler','total_s')):
            ax=axes[k,j]
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis='y',color=grid,lw=.8)
            ax.tick_params(length=0,pad=6,labelsize=9.1)
            ax.axvline(.50,color=muted,ls=(0,(3,3)),lw=1.2,alpha=.78)
            for ix,alpha in enumerate(lines):
                data=sorted([b for b in rows if b['r']==str(r) and b['method']==m
                        and b['alpha']==alpha],key=lambda z:float(z['beta']))
                assert len(data)==8
                x=np.array([float(z['beta']) for z in data])
                y=np.array([float(z[metric]) for z in data])
                color=colors[j%2] if pool else colors[ix]
                ax.plot(x,y,marker=('o','s','^')[ix],markersize=6.6,markeredgewidth=.65,
                        markeredgecolor='white',color=color,lw=2.2 if pool else 1.8)
            ax.set_xlim(.285,.715)
            if pool:
                ax.set_xticks([17/57,.4,.5,.6,.7],['.298','.40','.50','.60','.70'])
            else:
                ax.set_xticks(x,[f'{v:.2f}' if v>.3 else '.298' for v in x])
            if k==0:
                ax.set_xticklabels([])
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            else:
                ax.set_xlabel('Assumed insertion share β',labelpad=9)
                ax.yaxis.set_major_locator(MaxNLocator(5))
            if j==0:ax.set_ylabel('Block error rate' if k==0 else 'Total time (seconds)',labelpad=10,fontsize=10.5)
    for line in range(2):
        top=max(ax.get_ylim()[1] for ax in axes[line])
        if not line:
            top=min(1.,max(.25,np.ceil((top-.039)*4)/4))
            max_data=max(float(b['bler']) for b in rows if (b['alpha']=='all' if pool else (b['alpha']!='all' and b['r']==str(depth))))
            top=max(top,np.ceil(max_data*4)/4)
        for ax in axes[line]:
            ax.set_ylim((-top*.04,top*1.04) if line==0 else (-top*.03,top*1.04))
            if line==0:ax.set_yticks(np.linspace(0,top,round(top*4)+1) if top>=.5 else [0,.1,.2,.25])
    title='BLER and runtime across decoder assumptions' if pool else f'Effect of the assumed insertion share at {depth} reads'
    fig.text(.036,.925,title,fontsize=19,weight='bold')
    if pool:
        note='24 paired blocks per point    •    Eight at each of three error scales    •    Fixed physical insertion share of 0.298'
        footer='50 reads at α = 0.90, 0.95 and 1.05.      100 reads at α = 1.30, 1.50 and 1.65.      Each depth has its own mix of error scales.'
    else:
        note='Eight paired blocks per point    •    Fixed physical insertion share of 0.298'
        footer='One block changes BLER by 12.5 percentage points. Curves with the same BLER can overlap.'
        handles=[Line2D([0],[0],color=colors[k],marker=('o','s','^')[k],label=f'α = {float(a):.2f}')
                 for k,a in enumerate(lines)]
        fig.legend(handles=handles,ncol=3,frameon=False,loc='upper right',
                   bbox_to_anchor=(.97,.908),columnspacing=1.2,handlelength=1.8)
    fig.text(.036,.866,note,color=muted,fontsize=10.5)
    fig.text(.036,.055,footer,color=muted,fontsize=9.6)
    fig.text(.036,.024,'Dashed line marks β = 0.50. Times include failed blocks and retries. These curves use the initial sweep only.',color=muted,fontsize=9.6)
    fig.savefig(root/('sweep.png' if pool else f'sweep_{depth}.png'),dpi=160)
    plt.close(fig)


def paired():
    source=load('summary.csv')
    main=[z for z in source if z['phase']=='confirm' and z['alpha']=='all']
    harder=[z for z in source if z['phase']=='repeat']
    pairs=[]
    for group in (main,harder):
        for alt in group:
            if alt['label']=='0.50':continue
            base=next(z for z in group if z['r']==alt['r'] and z['method']==alt['method'] and z['label']=='0.50')
            pairs.append((base,alt))
    assert len(pairs)==8
    fig=plt.figure(figsize=(12.2,7.15))
    ax=fig.add_axes([.556,.18,.345,.64])
    xx=.035
    cols=[xx,.105,.196,.268,.402]
    fig.text(xx,.934,'Decoder time and failures relative to β = 0.50',weight='bold',fontsize=19)
    fig.text(xx,.883,'Each row compares the same blocks at β = 0.50 and the listed alternative. Negative changes favor the alternative.',fontsize=11,color=muted)
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.set_ylim(-.55,10.55)
    low=min(float(z['time_lo']) for a,z in pairs)-1
    high=max(float(z['time_hi']) for a,z in pairs)-1
    ax.set_xlim(min(-.5,np.floor(5*low)/5)-.04,max(.2,np.ceil(5*high)/5)+.04)
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis='x',lw=.8,color=grid)
    ax.axvline(0,color=muted,lw=1.15,ls='--')
    ax.tick_params(length=0,pad=7)
    def vert(y):
        return .18+.64*(y+.55)/11.10
    for i,(a,b) in enumerate(pairs):
        y=9-i-(1.98 if i>3 else 0)
        if i in (0,4):
            title=('Confirmation    /    36 blocks across three scales' if i==0
                   else 'High-noise repeat    /    24 fresh blocks at α = 1.80')
            fig.text(xx,vert(y+1.08),title,fontsize=11.3,weight='bold',va='center')
        text=[b['r'],b['method'],b['label'],a['failures']+'  →  '+b['failures'],
              f"{float(a['total_s']):.1f}  →  {float(b['total_s']):.1f}"]
        for x,label in zip(cols,text):
            fig.text(x,vert(y),label,va='center',fontsize=10.65)
        c=colors[0] if b['method']=='D-AGP' else colors[1]
        est,lo,hi=(float(b[k])-1 for k in ('time_ratio','time_lo','time_hi'))
        ax.plot([lo,hi],[y,y],color=c,lw=2.9,solid_capstyle='round')
        ax.scatter([est],[y],s=88,c=c,edgecolors='white',linewidths=1.3,zorder=4)
        fig.text(.964,vert(y),f'{est:+.1%}',ha='right',fontsize=11,va='center',weight='bold',color=c)
    for x,header in zip(cols+[.556],['Reads','Decoder','Alt. β','Failures','Seconds','Change in total decoder time']):
        fig.text(x,.835,header,weight='bold',fontsize=10,color=muted)
    fig.text(xx,.071,'Lines show pointwise 95% paired bootstrap intervals. The dashed line marks equal time. Failed blocks and retries are included.',fontsize=10,color=muted)
    fig.text(xx,.035,'At 50 reads, α = 0.90, 0.95 and 1.05. At 100 reads, α = 1.30, 1.50 and 1.65. The additional test is reported separately.',fontsize=10,color=muted)
    fig.savefig(root/'paired.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    rows=[x for x in load('summary.csv') if x['phase']=='sweep']
    for r in (None,50,100):
        chart(rows,r)
    paired()
