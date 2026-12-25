from .confirm import *
import itertools
from collections import defaultdict
from statistics import mean
def exact(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,j) for j in range(min(w,l)+1))/2**n)
def cp(k,n):
    def lower(k):
        if not k:return 0.
        lo,hi=0.,1.
        for _ in range(56):
            p=(lo+hi)/2
            if sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(k))>.975:lo=p
            else:hi=p
        return (lo+hi)/2
    return lower(k),1-lower(n-k)
def summarize(r,a,i,m,h,slot):
    fail=int(h[-1]['errors']>0)
    row=dict(r=r,alpha=a/100,index=i,policy=m,band=stratum(r,a),slot=slot,failed=fail,
       wrong=h[-1]['errors'],undetected=fail*h[-1]['ok'],rounds=len(h),iterations=sum(v['it'] for v in h),
       first_s=h[0]['seconds'],retry_s=sum(v['seconds'] for v in h[1:]),first_k=h[0]['candidates']/2048,
       first_miss=h[0]['excluded'],bits=h[0]['bits'],ser=h[0]['inner_errors']/2048,
       residual=h[0]['errors'],retried=int(len(h)>1),second_k=h[1]['candidates']/2048 if len(h)>1 else None,
       second_miss=h[1]['excluded'] if len(h)>1 else None,work=sum(v['candidates'] for v in h)/2048)
    for field in ['seconds','prep','ldpc','feedback','app']:row[field]=sum(v[field] for v in h)
    return row
def compare(group,pairs,ref,m):
    # uniform within-cell resampling of complete, paired blocks
    n=len(pairs); x=[a for a,b in pairs]; y=[b for a,b in pairs]
    w=sum(a['failed']<b['failed'] for a,b in pairs); l=sum(a['failed']>b['failed'] for a,b in pairs)
    diff=sum(a['seconds']!=b['seconds'] for a,b in pairs)
    boot=np.zeros((10000,5))
    rng=np.random.default_rng(73145)
    strat=defaultdict(list)
    for a,b in pairs:strat[a['r'],a['alpha']].append((a['seconds'],b['seconds'],a['failed']-b['failed'],a['cpu'] or 0,b['cpu'] or 0))
    for k in sorted(strat):
        pop=np.array(strat[k]);size=len(pop)
        boot+=pop[rng.integers(size,size=(len(boot),size))].sum(1)
    lo,hi=np.quantile(boot[:,0]/boot[:,1],[.025,.975]);dl,dh=np.quantile(boot[:,2]/n,[.025,.975])
    secs=sum(a['seconds'] for a in x)
    cstat=[None]*3
    if x[0]['cpu']:
        cstat=[sum(v['cpu'] for v in x)/sum(v['cpu'] for v in y),*np.quantile(boot[:,3]/boot[:,4],[.025,.975])]
    return dict(cpu_ratio=cstat[0],cpu_low=cstat[1],cpu_high=cstat[2],group=group,policy=m,reference=ref,n=n,independently_timed=diff,rescued=w,lost=l,
        exact_p=exact(w,l),bler_diff=(l-w)/n,diff_lo=dl,diff_hi=dh,
        time_ratio=secs/sum(a['seconds'] for a in y),ratio_lo=lo,ratio_hi=hi)
def totals(group,m,x):
    n=len(x); fail=sum(u['failed'] for u in x);lo,hi=cp(fail,n)
    row=dict(group=group,policy=m,n=n,failures=fail,bler=fail/n,ci_low=lo,ci_high=hi,
         undetected=sum(a['undetected'] for a in x),seconds=sum(a['seconds'] for a in x),
         p95_s=np.quantile([a['seconds'] for a in x],.95),retries=sum(a['retried'] for a in x))
    for field in ['rounds','iterations','seconds','first_s','retry_s','prep','app','ldpc','feedback','first_k','first_miss','bits','ser','residual','second_k','second_miss','work','cpu']:
        v=[a[field] for a in x if a[field]!=None]
        row['mean_'+field]=mean(v) if v else None
    return row
def analyze(phase,ks,func):
    groups=defaultdict(list);rows=[]; byblock={}
    for k in ks:
        r,a,i=k;opts=func(r,a)
        d=json.loads(path(k,phase).read_text())
        data=d if phase=='pilot' else d['paths']
        validate(data,opts)
        byblock[k]={}
        for j,m in enumerate(opts):
            u=summarize(r,a,i,m,data[m],None if phase=='pilot' else d['order'][j])
            u['cpu']=None if phase=='pilot' else d['cpu'][m]
            rows.append(u);byblock[k][m]=u
        for g in ['all',str(r),stratum(r,a),f'{r}/{a/100:.2f}']:groups[g].append(k)
    table(phase+'_blocks.csv',rows)
    summary=[];paired=[]
    for group,keys in groups.items():
        for m in opts:
            summary.append(totals(group,m,[byblock[k][m] for k in keys]))
        for m,ref in itertools.permutations(opts,2):
            if phase=='pilot' and ref!='TwoStage':continue
            pairs=[(byblock[k][m],byblock[k][ref]) for k in keys]
            paired.append(compare(group,pairs,ref,m))
            if phase=='test' and group=='all':
                subset=[p for k,p in zip(keys,pairs) if func(*k[:2])[m]!=func(*k[:2])[ref]]
                if subset and len(subset)<len(keys):paired.append(compare('different',subset,ref,m))
    table(phase+'_summary.csv',summary);table(phase+'_paired.csv',paired)
    for row in sorted([u for u in summary if u['group']=='all'],key=lambda x:(x['failures'],x['seconds'])):
        print(phase,row['policy'],row['failures'],round(row['seconds'],2),round(row['mean_rounds'],2),row['undetected'])
    if phase!='pilot':
        for v in paired:
            if v['group']=='all' and v['reference']=='TwoStage':print(v)
if __name__=='__main__':
    analyze('pilot',jobs(PILOT,START),options)
    if len(list((ROOT/'test').glob('*.json')))==N*len(GRID):analyze('test',jobs(N,TEST_START),arms)
