"""Policy sweep with identical first rounds shared and charged to every arm."""
from .calibrate import *
from pruning50.run import check_path
from random import Random
import hashlib
PILOT=8
START=51000
def fit():
    summaries=[]; fitted={}
    for r,a in GRID:
        d=json.loads((ROOT/f'cal/{r}-{a}.json').read_text())
        rows=d['rows']; cuts=d['cuts']; h=[u for u in rows if 'retry' in u]
        retry=float(np.quantile([u['retry'] for u in h],.99)) if h else cuts['99.9']
        stats={}
        for q in cuts:
            sub=[u for u in rows if u['q']==q]
            stats[q]={m:float(np.mean([u[m] for u in sub])) for m in ['ser','bits','k','omit']}
            summaries.append(dict(r=r,a=a,q=q,tau=cuts[q],**stats[q],retry_blocks=len(h),tau2=retry))
        qs=list(map(str,QS))
        best=max(qs,key=lambda q:stats[q]['bits'])
        feasible=[q for q in qs if stats[q]['bits']>=5.1]
        info=feasible[0] if feasible else best
        rel=next(q for q in qs if stats[q]['bits']>=stats[best]['bits']-.10)
        pc=stats['full']['ser']
        eps=np.clip(.2*(.25-pc)/(1-pc),.001,.05)
        assert eps==.001
        fitted[f'{r}-{a}']=dict(cuts=cuts,info=info,feasible=bool(feasible),rel=rel,retry=retry,n=len(h))
    table('calibration.csv',summaries)
    dump('fit.json',fitted)
@lru_cache(None)
def model(r,a):
    return json.loads((ROOT/'fit.json').read_text())[f'{r}-{a}']
def options(r,a):
    f=model(r,a); c=f['cuts']; base=c['97']; wide=c['99.9']; x=a/100+.005*(100-r)
    curve=max(FIX,12.15545736+27.47039389*(x-1.20))
    cond=max(wide,f['retry'])
    # tuples: first, retry, increment per additional retry
    return {'Full':(None,None,0),'Original':(base,base,0),'TwoStage':(base,wide,0),
            'Wide':(wide,wide,0),'Tight':(c['95'],wide,0),'Aggressive':(c['90'],wide,0),
            'Info':(c[f['info']],wide,0),'Relative':(c[f['rel']],wide,0),
            'Curve':(FIX,curve,0),'Conditional':(base,cond,0),'Ramp':(base,wide,1.5),
            'Hybrid':(c[f['rel']],cond,0),'Scale':(base,curve,0),
            'Gate':(wide if r==50 and a<=85 else base,wide,0),
            'SoftStart':(c['95'],curve,0)}
def run(inp,opts,seed,share=True):
    code,cfg,x,w=inp; ix=np.arange(2048)
    rng=Random(seed)
    results={}
    groups={}
    for m,(t,_,_) in opts.items():groups.setdefault(t if share else m,[]).append(m)
    keys=list(groups);rng.shuffle(keys)
    for key in keys:
        methods=groups[key]
        cache={}
        def step(t,g=None,ext=None,prior=None):
            tic=time.perf_counter()
            if g is not None:prior=update(g,ext,prior,True)
            t0=time.perf_counter()
            gam,p,prep,app=fast.inner(w,(cfg[0],cfg[1],{'agp':t}),'full' if t is None else 'agp',prior,cache)
            t1=time.perf_counter()
            y,ok,it,e=fast.decode(code,gam,20)
            t2=time.perf_counter()
            assert np.all(np.isfinite(gam)) and np.allclose(gam.sum(1),1)
            omit=p[ix,x]==0
            row=dict(tau=t,seconds=t2-tic,feedback=t0-tic,prep=prep,app=app,ldpc=t2-t1,
               errors=int((y!=x).sum()),ok=int(ok),it=int(it),excluded=int(omit.sum()),candidates=int((p>0).sum()),
               bits=float(8+np.log2(np.maximum(gam[ix,x],1e-12)).mean()),inner_errors=int((gam.argmax(1)!=x).sum()))
            return row,gam,e,prior
        first,g0,e0,_=step(opts[methods[0]][0])
        rng.shuffle(methods)
        done={}
        for m in methods:
            _,b,slope=opts[m]
            if (b,slope) not in done:
                h=[first];g,e,prior=g0,e0,None
                while not h[-1]['ok'] and len(h)<20:
                    tau=b if not slope else min(20.,b+slope*(len(h)-1))
                    row,g,e,prior=step(tau,g,e,prior)
                    h.append(row)
                done[b,slope]=h
            results[m]=done[b,slope]
    return results
def work(k):
    r,a,i=k
    path=f'pilot/{r}-{a}-{i}.json'
    inp=sample(*k)
    out=run(inp,options(r,a),f'{r}-{a}-{i}')
    dump(path,out)
def jobs(n=8,start=51000,grid=GRID):
    rng=Random(582221)
    result=[]
    for i in range(start,start+n):
        j=[(r,a,i) for r,a in grid];rng.shuffle(j);result+=j
    return result
if __name__=='__main__':
    fit()
    (ROOT/'pilot').mkdir(exist_ok=True)
    pool(work,[k for k in jobs(PILOT,START) if not (ROOT/('pilot/%d-%d-%d.json'%k)).exists()])
