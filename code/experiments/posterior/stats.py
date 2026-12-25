from pathlib import Path
import math,csv,statistics as st
from collections import Counter
import numpy as np
base=Path(__file__).parent
methods=['Full APP','D-APP','AGP','D-AGP']
alphas=[105,110,115,120]
def read(path):
    with (base/path).open() as f:return list(csv.DictReader(f))
paper={round(100*float(r['alpha'])):float(r['paper_bler_approx']) for r in read('../fig14/paper.csv')}
rows=read('blocks.csv')
groups={(int(r['a100']),int(r['index']),r['method']):r for r in rows}
def interval(n,k):
    def invert(j,target):
        lo,hi=0.,1.
        for _ in range(58):
            p=(lo+hi)/2
            s=math.fsum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(j+1))
            if s>target:lo=p
            else:hi=p
        return (lo+hi)/2
    return invert(k-1,.975) if k else 0.,invert(k,.025) if k<n else 1.
def report():
    for a in alphas:
        rr=[r for r in rows if int(r['a100'])==a]
        print(a,len(rr)//4,[(m,sum(int(r['errors'])>0 for r in rr if r['method']==m),round(sum(float(r['seconds']) for r in rr if r['method']==m)*4/max(len(rr),1),2)) for m in methods])
if __name__=='__main__':
    report()
    if len(rows)<1600:quit()
    assert len(rows)==len(groups)==1600
    for a in alphas:
        for i in range(100):
            v=[groups[a,i,m] for m in methods]
            for u,w in (v[:2],v[2:]):
                assert (u['first_errors'],u['first_iterations'])==(w['first_errors'],w['first_iterations'])
            for r in v:
                assert 1<=int(r['rounds'])<=20 and int(r['iterations'])<=20*int(r['rounds'])
                assert int(r['syndrome_zero']) or int(r['rounds'])==20
                assert int(r['errors']) or int(r['syndrome_zero'])
        for m in methods:
            assert sorted(Counter(groups[a,i,m]['order'] for i in range(100)).values())==[25]*4
    with (base/'summary.csv').open('w') as f:
        out=csv.writer(f)
        out.writerow('alpha method n errors bler lo95 hi95 total_s mean_s median_s mean_rounds mean_iterations undetected_errors paper_full_approx'.split())
        for a in alphas+[0]:
            for m in methods:
                sub=[r for r in rows if (not a or int(r['a100'])==a) and r['method']==m]
                n=len(sub)
                k=sum(int(r['errors'])>0 for r in sub)
                t=[float(r['seconds']) for r in sub]
                res=[a/100 if a else 'all',m,n,k,k/n,*(interval(n,k) if a else ('','')),sum(t),st.mean(t),st.median(t),st.mean(int(r['rounds']) for r in sub),st.mean(int(r['iterations']) for r in sub),sum(int(r["errors"])>0 and int(r["syndrome_zero"])==1 for r in sub),paper[a] if a and m==methods[0] else '']
                out.writerow(res)
                if not a or m==methods[0]:print(res)
    rng=np.random.default_rng(10)
    with (base/'paired.csv').open('w') as f:
        out=csv.writer(f)
        out.writerow('baseline alternative rescued lost mcnemar_p speedup speedup_low95 speedup_high95'.split())
        indices=rng.integers(100,size=(5000,4,100))+np.arange(4)[None,:,None]*100
        for j,m in enumerate(methods):
            for v in methods[j+1:]:
                def values(method,key):return np.array([float(groups[a,i,method][key]) for a in alphas for i in range(100)])
                b=values(m,'errors')>0
                c=values(v,'errors')>0
                x,y=int((b&~c).sum()),int((c&~b).sum())
                p=min(1,2*sum(math.comb(x+y,i) for i in range(min(x,y)+1))/2**(x+y))
                t,u=values(m,'seconds'),values(v,'seconds')
                q=t[indices].sum((1,2))/u[indices].sum((1,2))
                out.writerow([m,v,x,y,p,t.sum()/u.sum(),*np.quantile(q,[.025,.975])])
