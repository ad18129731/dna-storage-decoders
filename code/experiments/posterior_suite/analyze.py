"""Validate the three cohorts before aggregating. Never pool timings across cohorts."""
import csv
import hashlib
import json
import math
from collections import Counter
from statistics import mean, median
from . import DESIGNS, ROOT, METHODS
from .run import check, checkpoint, signature


def read(name):
    with (ROOT.parent/name).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    tmp=(ROOT/name).with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(ROOT/name)


def verify_sources():
    if not __debug__:
        raise RuntimeError('Validation must be enabled')
    if json.loads((ROOT/'raw/protocol.json').read_text())!=signature():
        raise ValueError('Checkpoint protocol changed')
    manifest=json.loads((ROOT.parent/'audit/manifest.json').read_text())['sha256']
    # The original audit recorded only the Figure 14 and waterfall inputs.
    manifest['blocks.csv']='0e18f24643eb26668cbca5bc810b22335bc302e90c87094fb7322d616d3a2242'
    for name in ['blocks.csv','posterior/blocks.csv','fig14/trials.csv','fig14/feedback/paired.csv','fig14/paper.csv']:
        if hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()!=manifest[name]:
            raise ValueError(f'Unexpected change to the saved input {name}')


def table(rows,key,expected):
    indexed={key(r):r for r in rows}
    assert len(indexed)==len(rows)==expected
    return indexed


def checked_runs():
    # Audit every already available outcome against the newly measured calls.
    low=table(read('blocks.csv'),lambda r:(round(100*float(r['alpha'])),int(r['block']),r['method']),192)
    key=lambda r:(int(r['a100']),int(r['index']))
    pilot=table(read('fig14/trials.csv'),key,500)
    replay=table(read('fig14/feedback/paired.csv'),key,82)
    assert set(replay)=={k for k,v in pilot.items() if int(v['rounds'])>1}
    prior=table(read('posterior/blocks.csv'),lambda r:(*key(r),r['method']),1600)
    records=[]; profile=[]
    for design,(seed,stream,alphas,count) in DESIGNS.items():
        for a in alphas:
            for i in range(count):
                if design!='waterfall':
                    k=(design,a,i)
                    raw=json.loads(checkpoint(k).read_text())
                    check(k,raw)
                for m in METHODS:
                    base=dict(design=design,feedback='posterior',matrix_seed=seed,stream=stream,
                              alpha=a/100,index=i,method=m)
                    if design=='waterfall':
                        r=prior[a,i,m]
                        n,it,e,ok,fe,fi=[int(r[x]) for x in ('rounds','iterations','errors','syndrome_zero','first_errors','first_iterations')]
                        seconds=float(r['seconds'])
                        source='existing posterior'
                    else:
                        path=raw['paths'][m]
                        n=len(path)
                        it=sum(r['iterations'] for r in path)
                        e,ok=path[-1]['errors'],path[-1]['parity']
                        fe,fi=path[0]['errors'],path[0]['iterations']
                        seconds=sum(r['seconds'] for r in path)
                        source='new method'
                        profile.append(dict(**base,rounds=n,seconds=seconds,shared=path[0]['seconds'] if m in ('D-APP','D-AGP') else 0,
                                            **{t:sum(r[t] for r in path) for t in ('prep','app','ldpc')},
                                            update=sum(r['feedback'] for r in path)))
                        if design=='low':
                            old=low[a,i,m]
                            source='posterior retry'
                            if int(old['rounds'])==1:
                                assert (n,it,e)==(1,int(old['iterations']),int(old['symbol_errors']))
                                source='verified first round'
                            else:
                                assert n>1
                        elif m=='Full APP':
                            old=pilot[a,i]
                            if (a,i) in replay:
                                rep=replay[a,i]
                                assert [int(v) for v in rep['post_path'].split()]==[r['errors'] for r in path]
                                assert (n,it,e,ok)==tuple(int(rep['post_'+v]) for v in ['rounds','iterations','errors','parity'])
                                source='verified posterior replay'
                            else:
                                assert (n,it,e,ok)==(1,int(old['iterations']),int(old['errors']),int(old['syndrome_zero']))
                                source='verified first round'
                    assert math.isfinite(seconds) and seconds>0
                    assert 1<=n<=20 and 20*(n-1)<it<=20*n and 1<=fi<=20
                    assert (ok or (n==20 and it==400)) and (ok or e>0)
                    if n==1:assert (it,e)==(fi,fe)
                    records.append(dict(**base,seconds=seconds,rounds=n,iterations=it,errors=e,syndrome_zero=ok,
                                        first_errors=fe,first_iterations=fi,source=source))
                for u,v in (records[-4:-2],records[-2:]):
                    assert (u['first_errors'],u['first_iterations'])==(v['first_errors'],v['first_iterations'])
    assert len(records)==len(set((r['matrix_seed'],r['stream'],r['alpha'],r['index'],r['method']) for r in records))==3792
    return records,profile


def interval(n,k):
    # Two-sided exact Clopper-Pearson bounds for one fixed alpha.
    def inv(j,target):
        lo,hi=0.,1.
        for _ in range(60):
            p=(lo+hi)/2
            prob=math.fsum(math.comb(n,t)*p**t*(1-p)**(n-t) for t in range(j+1))
            if prob>target:lo=p
            else:hi=p
        return (lo+hi)/2
    return inv(k-1,.975) if k else 0.,inv(k,.025) if k<n else 1.


def summarize(records):
    data=[]
    for name,(_,_,alphas,_) in DESIGNS.items():
        for a in [x/100 for x in alphas]+['all']:
            for m in METHODS:
                sub=[r for r in records if r['design']==name and r['method']==m and (a=='all' or r['alpha']==a)]
                n=len(sub)
                errors=sum(r['errors']>0 for r in sub)
                times=[r['seconds'] for r in sub]
                lo,hi=interval(n,errors) if a!='all' else ('','')
                if m=='Full APP': baseline=sum(times)
                data.append(dict(design=name,alpha=a,method=m,blocks=n,failures=errors,bler=errors/n,lo95=lo,hi95=hi,
                                 total_s=sum(times),mean_s=mean(times),median_s=median(times),speedup_vs_full=baseline/sum(times),
                                 mean_rounds=mean(r['rounds'] for r in sub),mean_iterations=mean(r['iterations'] for r in sub),
                                 undetected=sum(r['errors']>0 and r['syndrome_zero'] for r in sub)))
    return data


def compare(records):
    # Different test streams, same seed-zero matrix. Only combine reliability.
    out=[]
    for ref in read('fig14/paper.csv'):
        a=float(ref['alpha'])
        for m in METHODS:
            r=[x for x in records if x['matrix_seed']==0 and x['alpha']==a and x['method']==m]
            n=len(r)
            assert n==(200 if a in (1.05,1.1) else 100)
            k=sum(x['errors']>0 for x in r)
            lo,hi=interval(n,k)
            out.append(dict(alpha=a,method=m,n=n,failures=k,bler=k/n,lo95=lo,hi95=hi,
                            paper_full_approx=ref['paper_bler_approx'] if m=='Full APP' else ''))
    return out


def measured_stages(profile):
    """Accumulate each actual round once, regardless of the number of branches."""
    seconds=Counter()
    rounds=0
    for design,(_,_,alphas,count) in DESIGNS.items():
        if design=='waterfall':
            continue
        for a in alphas:
            for i in range(count):
                paths=json.loads(checkpoint((design,a,i)).read_text())['paths']
                for name,path in paths.items():
                    start=int(name in ('D-APP','D-AGP'))
                    for r in path[start:]:
                        rounds+=1
                        seconds.update({k:r[k] for k in ('seconds','prep','app','ldpc','feedback')})
    total=seconds.pop('seconds')
    assert math.isclose(total,sum(r['seconds']-r['shared'] for r in profile))
    assert rounds==sum(r['rounds']-(r['shared']>0) for r in profile)
    seconds['other']=total-sum(seconds.values())
    print('Actual rounds',rounds,'summed worker seconds',round(total,3))
    return [dict(stage=k,worker_s=v,fraction=v/total) for k,v in seconds.items()]


def main():
    verify_sources()
    records,profile=checked_runs()
    summary=summarize(records)
    comparison=compare(records)
    stages=measured_stages(profile)
    print(Counter(r['source'] for r in records))
    for r in summary:
        if r['alpha']=='all':print(r)
    print('Per-stage inclusive seconds', {k:round(sum(r[k] for r in profile),3)
          for k in ('seconds','prep','app','ldpc','update','shared')})
    print('Rounds charged',sum(r['rounds'] for r in profile),'duplicate rounds avoided',sum(r['shared']>0 for r in profile))
    write('blocks.csv',records)
    write('profile.csv',profile)
    write('stages.csv',stages)
    write('summary.csv',summary)
    write('figure14.csv',comparison)


if __name__=='__main__':
    main()
