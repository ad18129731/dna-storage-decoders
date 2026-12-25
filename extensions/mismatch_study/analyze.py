"""Rebuild analysis from saved histories and first-pass diagnostics, using only NumPy."""
from pathlib import Path
from collections import defaultdict
import json,csv,math
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
PILOT=BASE/'channel_mismatch'
BETA=BASE/'beta_sweep'
METHODS=('D-AGP','D-APP')
cells=[(50,90),(100,130)]
profiles=['matched','low20','high20','equal_indels','symmetric_sub']
extras=['even80','even120','sub120','indel120']
def read(f):
    with f.open() as stream:return list(csv.DictReader(stream))
def write(f,rows):
    with (ROOT/f).open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for u in rows for k in u)))
        out.writeheader();out.writerows(rows)
def get(f):return json.loads(f.read_text())
def exact(k,n):
    def val(j,target):
        lo=0.;hi=1.
        for _ in range(60):
            p=(lo+hi)/2
            prob=math.fsum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(j+1))
            if prob>target:lo=p
            else:hi=p
        return (lo+hi)/2
    return 0 if k==0 else val(k-1,.975),1 if k==n else val(k,.025)
def paired(x,y):
    gain=int((x<y).sum());loss=int((x>y).sum());d=gain+loss
    p=min(1.,2*sum(math.comb(d,i) for i in range(min(gain,loss)+1))/2**d)
    return dict(rescued=gain,lost=loss,delta_bler=(loss-gain)/len(x),paired_p=p)
def holm(rows):
    prev=0
    for j,row in enumerate(sorted(rows,key=lambda u:u['paired_p'])):
        row['p_holm']=prev=max(prev,min(1.,(len(rows)-j)*row['paired_p']))
def ci(v,draw):
    return np.quantile(v[draw].mean(axis=1),[.025,.975])
def arr(rows,k):return np.array([u[k] for u in rows])
def validate(h,m):
    assert 1<=len(h)<=20
    for j,t in enumerate(h):
        assert 1<=t['it']<=20 and 0<=t['errors']<=2048
        assert (t['ok']==1 and j+1==len(h)) or (not t['ok'] and t['it']==20 and t['errors']>0)
        assert 2048<=t['candidates']<=524288 and np.isfinite(t['nll']) and t['seconds']>0
        assert 0<=t['both']<=min(t['errors'],t['excluded'])
        if m=='D-APP':assert t['excluded']==0 and t['candidates']==524288
        if j:assert t['excluded']==h[j-1]['excluded']+t['dropped']-t['reentered']
    assert len(h)==20 or h[-1]['ok']
def loadblocks():
    paths={};blocks={};rounds=[];digests=set()
    def add(key,stamp,h,origin):
        r,a,i,p,m=key
        validate(h,m)
        assert key not in paths
        paths[key]=h
        u=h[0];z=h[-1]
        row=dict(reads=r,alpha=a/100,index=i,profile=p,method=m,origin=origin,digest=stamp)
        for j,k in enumerate(h,1):rounds.append(dict(**row,step=j,**k))
        blocks[key]=dict(**row,failed=int(z['errors']>0),undetected=int(z['errors']>0 and z['ok']),errors=z['errors'],rounds=len(h),
            iterations=sum(t['it'] for t in h),seconds=math.fsum(t['seconds'] for t in h),inner_ser=u['inner_errors']/2048,first_ldpc_errors=u['errors'],nll=u['nll'],miss=u['excluded']/2048,k=u['candidates']/2048,final_miss=z['excluded']/2048)
    for r,a in cells:
        for i in range(20):
            d=get(PILOT/'raw'/f'{r:03}-{a:03}-{i:03}.json')
            stamp=d['digest']
            assert d['key']==[r,a,i] and stamp not in digests
            digests.add(stamp)
            for p in profiles:
                for m in METHODS:add((r,a,i,p,m),stamp,d['profiles'][p][m],'channel_mismatch')
            if r==50:
                q=get(BASE/'pruning50/raw'/f'50-090-{i:03}.json')
                assert (q['r'],q['a100'],q['index'])==(r,a,i)
                for m,t in zip(METHODS,['Q97','D-APP']):
                    cols=['it','ok','errors','inner_errors','nll','candidates','excluded']
                    stats=lambda h:[[u[c] for c in cols] for u in h]
                    assert stats(q['paths'][t])==stats(d['profiles']['matched'][m])
                add((r,a,i,'matchedwide','D-AGP'),stamp,q['paths']['Q99'],'pruning50')
            for p in ['even80','even120']+(['sub120','indel120'] if i<8 else [])+(['low20wide'] if r==50 else []):
                t=get(ROOT/'raw'/f'{r:03}-{a:03}-{i:03}-{p}.json')
                assert t['digest']==stamp and t['key']==[r,a,i,p]
                for m in METHODS[:1] if p=='low20wide' else METHODS:
                    add((r,a,i,p,m),stamp,t['methods'][m],'new')
    for t in read(PILOT/'blocks.csv'):
        key=int(t['reads']),round(100*float(t['alpha'])),int(t['index']),t['profile'],t['method']
        row=blocks[key]
        assert all(row[k]==int(t[k]) for k in ['rounds','iterations','errors','failed']) and row['digest']==t['digest']
        assert abs(float(t['total_s'])-row['seconds'])<1e-8
    assert len(blocks)==664 and sum(x['undetected'] for x in blocks.values())==0
    write('blocks.csv',list(blocks.values()));write('rounds.csv',rounds)
    return paths,blocks,digests
def summarize(paths,blocks):
    summaries=[];contrasts=[];interactions=[];trajectories=[];factors=[]
    rng=np.random.default_rng(543027)
    for r,a in cells:
        def group(p,m,n):return [blocks[r,a,i,p,m] for i in range(n)]
        def comp(p,m,q,b,n):
            cur=group(p,m,n);base=group(q,b,n);x=arr(cur,'failed');y=arr(base,'failed')
            assert (arr(cur,'digest')==arr(base,'digest')).all()
            out=dict(reads=r,alpha=a/100,profile=p,method=m,control=q,reference_method=b,n=n,failed=int(x.sum()),reference_failed=int(y.sum()),**paired(x,y))
            draws=rng.integers(n,size=(10000,n))
            for k in ['rounds','iterations','nll','miss','k']:
                v=arr(cur,k)-arr(base,k)
                out[k+'_change']=v.mean()
                out[k+'_lo'],out[k+'_hi']=ci(v,draws)
            contrasts.append(out)
        for p in profiles+extras+(['matchedwide','low20wide'] if r==50 else []):
            n=8 if p in ('sub120','indel120') else 20
            for m in METHODS[:1] if p.endswith('wide') else METHODS:
                rows=group(p,m,n)
                k=sum(t['failed'] for t in rows)
                lo,hi=exact(k,n)
                out=dict(reads=r,alpha=a/100,profile=p,method=m,n=n,failures=k,bler=k/n,lower95=lo,upper95=hi)
                for c in ['rounds','iterations','inner_ser','first_ldpc_errors','nll','miss','k','errors','final_miss']:
                    out[c]=arr(rows,c).mean()
                if p in profiles:out['pilot_sec_per_block']=arr(rows,'seconds').mean()
                summaries.append(out)
                for j in range(1,21):
                    active=[paths[r,a,i,p,m][j-1] for i in range(n) if len(paths[r,a,i,p,m])>=j]
                    succeeded=sum(u['rounds']<=j and not u['failed'] for u in rows)
                    residual=[h[min(j,len(h))-1]['errors'] for h in (paths[r,a,i,p,m] for i in range(n))]
                    trajectories.append(dict(reads=r,alpha=a/100,profile=p,method=m,n=n,step=j,active=len(active),solved=succeeded,median_errors=np.median(residual),mean_errors=np.mean(residual),error_excluded_share=(sum(t['both'] for t in active)/sum(t['errors'] for t in active)) if sum(t['errors'] for t in active) else ''))
                if p!='matched':comp(p,m,'matched',m,n)
                if p in extras:comp(p,m,'low20' if p=='even80' else 'high20',m,n)
                if p in ('even80','even120'):comp(p,m,'equal_indels',m,n)
                if p=='low20wide':comp(p,m,'low20',m,n);comp(p,m,'matchedwide',m,n)
                if p=='indel120':comp(p,m,'sub120',m,n)
            if not p.endswith('wide'):
                comp(p,METHODS[0],p,METHODS[1],n)
                if p!='matched':
                    out=dict(reads=r,alpha=a/100,profile=p,n=n)
                    draw=rng.integers(n,size=(10000,n))
                    for k in ['failed','rounds','nll']:
                        x,y=[arr(group(p,m,n),k)-arr(group('matched',m,n),k) for m in METHODS]
                        out[k+'_change_agp']=x.mean();out[k+'_change_app']=y.mean()
                        out[k+'_diff']=np.mean(x-y)
                        out[k+'_se']=np.std(x-y,ddof=1)/np.sqrt(n)
                        out[k+'_lo'],out[k+'_hi']=ci(x-y,draw)
                    interactions.append(out)
        for m in METHODS:
            for p in ['matched','indel120','sub120','high20','even120']:
                rows=group(p,m,8)
                factors.append(dict(reads=r,alpha=a/100,method=m,profile=p,n=8,failures=int(arr(rows,'failed').sum()),rounds=arr(rows,'rounds').mean(),nll=arr(rows,'nll').mean(),miss=arr(rows,'miss').mean()))
    original=[t for t in contrasts if t['profile'] in profiles[1:] and t['control']=='matched' and t['method']==t['reference_method']]
    assert len(original)==16
    holm(original)
    write('summary.csv',summaries);write('paired.csv',contrasts);write('interaction.csv',interactions)
    write('trajectories.csv',trajectories);write('components.csv',factors)
    for u in summaries:print(u['reads'],u['method'],u['profile'],u['failures'],*[round(u[x],4) for x in ['rounds','nll','miss','k']])

def analyze_words():
    words=read(ROOT/'words.csv')
    assert len(words)==2496 and len({u['digest'] for u in words})==64
    groups=defaultdict(list)
    for u in words:groups[int(u['reads']),u['profile'],u['method']].append(u)
    rows=[];rng=np.random.default_rng(170195)
    for (r,p,m),g in sorted(groups.items()):
        ref=groups[r,'all100',m]
        assert len(g)==32 and (arr(g,'digest')==arr(ref,'digest')).all()
        out=dict(reads=r,alpha=g[0]['alpha'],profile=p,method=m,n=32,mi=g[0]['mi'],md=g[0]['md'],ms=g[0]['ms'],cut=g[0]['cut'])
        draws=rng.integers(32,size=(10000,32))
        for k in ['nll','ser','miss','k','brier','confidence']:
            x=arr(g,k).astype(float);y=arr(ref,k).astype(float)
            out[k]=x.mean();out[k+'_delta']=(x-y).mean()
            out[k+'_lo'],out[k+'_hi']=ci(x-y,draws)
        rows.append(out)
    write('sensitivity.csv',rows)
    for r,a in cells:
        for p in sorted({u['profile'] for u in rows}):
            print(r,p,' '.join('%s %.3f/%.3f/%.3f'%(u['method'],u['nll'],u['ser'],u['miss']) for u in rows if u['reads']==r and u['profile']==p))
    # Within-word interaction. Negative values mean less damage with the even split.
    effects=[]
    for r,a in cells:
        for m in METHODS:
            for scale in ['80','120']:
                for measure in ['nll','ser','miss','brier']:
                    diffs=[]
                    for label in ['all','even']:
                        x,y=[arr(groups[r,label+t,m],measure).astype(float) for t in (scale,'100')]
                        diffs.append(x-y)
                    d=diffs[1]-diffs[0]
                    lo,hi=ci(d,rng.integers(32,size=(10000,32)))
                    effects.append(dict(reads=r,alpha=a/100,method=m,scale=int(scale)/100,measure=measure,
                                        physical_split_change=diffs[0].mean(),even_split_change=diffs[1].mean(),
                                        interaction=d.mean(),lower95=lo,upper95=hi,words=32))
    write('scale_by_split.csv',effects)
    checks=read(ROOT/'checks.csv')
    assert len(checks)==30 and not any(int(u['disagree']) for u in checks)
    assert max(map(float,arr(checks,'max_diff')))<1e-8
def beta_study():
    digests=set();runs={};rows=[];contrasts=[]
    raw=read(BETA/'blocks.csv')
    idx={(u['phase'],int(u['r']),round(float(u['alpha'])*100),int(u['index']),u['label'],u['method']):u for u in raw}
    for phase in ['sweep','confirm','stress','repeat']:
        for path in sorted((BETA/phase).glob('*.json')):
            t=get(path);ph,r,a,_=t['key'];i=t['index']
            assert ph==phase and t['digest'] not in digests
            digests.add(t['digest'])
            for trial in t['results']:
                p=trial['beta'];m=trial['method'];h=trial['rounds'];validate(h,m)
                key=phase,r,a,i,p,m;u=idx[key]
                assert u['digest']==t['digest'] and key not in runs
                assert int(u['rounds'])==len(h) and int(u['errors'])==h[-1]['errors']
                assert int(u['failed'])==(h[-1]['errors']!=0) and int(u['undetected'])==0
                assert abs(float(u['total_s'])-math.fsum(v['seconds'] for v in h))<1e-7
                runs[key]=h
    assert len(digests)==156 and len(runs)==len(raw)==1272
    for phase,r,m in sorted({(u[0],u[1],u[-1]) for u in runs}):
        grp={};keys=sorted({(u[2],u[3]) for u in runs if (u[0],u[1],u[-1])==(phase,r,m)})
        for p in sorted({u[-2] for u in runs if (u[0],u[1],u[-1])==(phase,r,m)},key=lambda v:0 if v=='matched' else float(v)):
            h=[runs[phase,r,a,i,p,m] for a,i in keys]
            x=np.array([int(v[-1]['errors']>0) for v in h])
            grp[p]=x
            rows.append(dict(phase=phase,reads=r,method=m,profile=p,n=len(x),failures=int(x.sum()),bler=x.mean(),rounds=np.mean([len(v) for v in h]),nll=np.mean([v[0]['nll'] for v in h]),seconds_per_block=sum(sum(t['seconds'] for t in v) for v in h)/len(h)))
        for p,q in [('0.50','matched'),('0.60','0.40'),('0.55','0.50'),('0.60','0.50'),('0.60','0.55')]:
            if p in grp and q in grp:
                contrasts.append(dict(phase=phase,reads=r,method=m,profile=p,control=q,n=len(keys),**paired(grp[p],grp[q])))
    write('beta.csv',rows);write('beta_paired.csv',contrasts)
    return digests,sum(map(len,runs.values()))
def main():
    assert __debug__
    analyze_words()
    b,br=beta_study()
    paths,blocks,d=loadblocks()
    assert not b&d
    summarize(paths,blocks)
    print('Unique inputs',len(d|b),'decodes',len(blocks)+1272,'new',sum(u['origin']=='new' for u in blocks.values()),'rounds',sum(map(len,paths.values()))+br)
if __name__=='__main__':main()

