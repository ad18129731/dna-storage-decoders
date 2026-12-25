"""Freeze candidate selection after the pilot. Confirm on fresh blocks, no shared timings across distinct schedules."""
from .trial import *
import platform
from posterior_suite.run import signature
N=24
TEST_START=52000
def path(k,phase):
    return ROOT/phase/('%d-%d-%d.json'%k)
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def validate(data,opts):
    assert set(opts)==set(data)
    identical={}
    for label,h in data.items():
        first,b,inc=opts[label]
        assert 1<=len(h)<=20 and (h[-1]['ok'] or len(h)==20)
        for j,t in enumerate(h):
            assert all(math.isfinite(x) for x in t.values() if x is not None)
            assert t['tau']==(first if j==0 else b if inc==0 else min(20.,b+inc*(j-1)))
            assert t['ok'] in (0,1) and 1<=t['it']<=20 and 0<t['seconds']<1e4
            assert 2048<=t['candidates']<=256*2048 and 0<=t['excluded']<=2048
            assert 0<=t['errors']<=2048 and 0<=t['inner_errors']<=2048
            assert (t['ok'] and j==len(h)-1) or (not t['ok'] and t['it']==20 and t['errors']>0)
            if first is None:assert t['candidates']==256*2048 and t['excluded']==0
            prefix=tuple(x['tau'] for x in h[:j+1])
            v=tuple(t[x] for x in ['ok','errors','it','excluded','candidates','bits','inner_errors'])
            assert identical.setdefault(prefix,v)==v
def stratum(r,a):
    offset=a-70-r/2
    return 'easy' if offset<=-10 else 'edge' if offset<=0 else 'stress'
def freeze():
    keys=jobs(PILOT,START); candidates=list(options(*GRID[0]))
    dataset={}; files={}
    for k in keys:
        f=path(k,'pilot')
        data=json.loads(f.read_text())
        validate(data,options(*k[:2]))
        dataset[k]=data;files[f.name]=digest(f)
    def perf(m,group=None):
        h=[d[m] for (r,a,i),d in dataset.items() if group is None or stratum(r,a)==group]
        return sum(u[-1]['errors']>0 for u in h),sum(t['seconds'] for u in h for t in u)
    # Always retain the two main comparators. Select one global challenger and a rule by relative scale.
    pool=[m for m in candidates if m not in ('Full','Original')]
    challenger=min([m for m in pool if m not in ('TwoStage','Curve')],key=perf)
    lookup={g:min(pool,key=lambda m:perf(m,g)) for g in ['easy','edge','stress']}
    mapping={};cut_rows=[]
    for r,a in GRID:
        opts=options(r,a)
        subset={m:opts[m] for m in ('TwoStage','Curve',challenger)}
        subset['ByScale']=opts[lookup[stratum(r,a)]]
        mapping[f'{r}-{a}']=subset
        for m,(c,b,step) in {**opts,**subset}.items():
            cut_rows.append(dict(r=r,alpha=a/100,band=stratum(r,a),policy=m,confirmed=int(m in subset),
              first_tau=c,retry_tau=b,step=step,first_min=math.exp(-c) if c else None,retry_min=math.exp(-b) if b else None))
    table('schedules.csv',cut_rows)
    sig=signature()
    for f in ['fig14_all/depth.py','fig14_all/kernels50.so','fig14_all/kernels80.so','cutoff_lab/calibrate.py','cutoff_lab/trial.py','cutoff_lab/fit.json','cutoff_lab/confirm.py']:
        sig['inputs'][f]=digest(ROOT.parent/f)
    record=dict(choices=lookup,challenger=challenger,grid=mapping,n=N,start=TEST_START,
        objective='fewest failed blocks then lowest summed seconds, by pilot band and global',pilot_hashes=files,env=sig)
    if (ROOT/'frozen.json').exists():assert json.loads((ROOT/'frozen.json').read_text())==json.loads(json.dumps(record))
    else:dump('frozen.json',record)
    print('frozen',challenger,lookup,sorted([(m,*perf(m)) for m in candidates],key=lambda x:x[1:]),flush=True)
@lru_cache(None)
def frozen():
    return json.loads((ROOT/'frozen.json').read_text())
def arms(r,a):
    return {m:tuple(v) for m,v in frozen()['grid'][f'{r}-{a}'].items()}
def independent(inp,opts,i):
    distinct=list(dict.fromkeys(opts.values()))
    n=len(distinct)
    if (i//n)%2:distinct.reverse()
    j=i%n
    distinct=distinct[j:]+distinct[:j]
    result={}
    cpu={}
    for t in distinct:
        tic=time.process_time()
        result[t]=run(inp,{'x':t},'one',False)['x']
        cpu[t]=time.process_time()-tic
    return {m:result[t] for m,t in opts.items()},[distinct.index(t)+1 for t in opts.values()],{m:cpu[t] for m,t in opts.items()}
def job(k):
    r,a,i=k
    opts=arms(r,a)
    inp=sample(*k)
    data,order,cpu=independent(inp,opts,i-TEST_START+GRID.index((r,a)))
    validate(data,opts)
    dump(path(k,'test'),dict(order=order,paths=data,cpu=cpu))
if __name__=='__main__':
    freeze()
    (ROOT/'test').mkdir(exist_ok=True)
    keys=jobs(N,TEST_START)
    for k in keys:
        if path(k,'test').exists():validate(json.loads(path(k,'test').read_text())['paths'],arms(*k[:2]))
    pool(job,[k for k in keys if not path(k,'test').exists()])
