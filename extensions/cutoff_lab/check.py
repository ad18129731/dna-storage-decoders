"""Direct NumPy APP reference on an independent word at each grid point.
Also compare alternative first-pass screens at nominal 97% calibration coverage."""
from .confirm import *
from app_calc import app_calc
from tune import keep

def test(k):
    r,a=k
    cp,score,old=config(r,a)
    rng=np.random.default_rng([48205,r,a])
    truth=rng.integers(256,size=128)
    word=s.transmit(truth,r,cp,rng)
    d=score(word)
    np.testing.assert_allclose(np.exp(-d).sum(1),1,atol=2e-12,rtol=0)
    checks=[]
    for tau in dict.fromkeys(u[0] for u in options(r,a).values()):
        mask=keep(d,tau) if tau is not None else np.ones_like(d,bool)
        p=mask/mask.sum(1,keepdims=True)
        g,pri,*_=fast.inner([word],(cp,score,{'agp':tau}),'full' if tau is None else 'agp')
        np.testing.assert_array_equal(mask,pri>0)
        ref=app_calc(word,s.W41,p,cp['p_ins'],cp['p_del'],cp['Dmin'],cp['Dmax'],cp['p_sub'])
        if tau is not None:
            ref*=mask
            ref/=ref.sum(1,keepdims=True)
            n=(~mask).sum(1,keepdims=True)
            ref=np.where(mask,ref*np.where(n>0,.99,1.),.01/np.maximum(n,1))
        np.testing.assert_allclose(g,ref,rtol=1e-7,atol=1e-8)
        checks.append(dict(r=r,alpha=a/100,tau=tau,max_error=float(abs(g-ref).max()),argmax_changes=int((g.argmax(1)!=ref.argmax(1)).sum())))
    def draw(seed,words):
        rng=np.random.default_rng([seed,r,a])
        x=rng.integers # preserve alternating word/channel draws
        symbols=[];scores=[]
        for j in range(words):
            z=x(256,size=128);symbols.extend(z)
            scores.append(score(s.transmit(z,r,cp,rng)))
        t=np.vstack(scores)
        raw=np.exp(-t);order=t.argsort(axis=1)
        rank=order.argsort(axis=1)
        mass=np.take_along_axis(raw,order,axis=1)
        before=np.take_along_axis(np.cumsum(mass,axis=1)-mass,rank,axis=1)
        return np.array(symbols),dict(Score=t,Gap=t-t.min(1,keepdims=True),Rank=rank+1,Mass=before)
    train,features=draw(70311,48)
    cuts={m:float(np.quantile(v[np.arange(len(train)),train],.97,method='higher' if m=='Rank' else 'linear')) for m,v in features.items()}
    assert cuts['Score']==old['agp']
    del features
    x,features=draw(69420,96)
    assets=[]
    for m,v in features.items():
        retained=keep(v,cuts[m])
        omissions=(~retained[np.arange(len(x)),x]).reshape(-1,128).mean(1)
        assets.append(dict(r=r,alpha=a/100,method=m,cutoff=cuts[m],n_words=len(omissions),coverage=float(1-omissions.mean()),mean_k=float(retained.sum(1).mean()),p95_k=float(np.quantile(retained.sum(1),.95))))
    dump('checks/%d-%d.json'%k,[checks,assets])
if __name__=='__main__':
    (ROOT/'checks').mkdir(exist_ok=True)
    pool(test,GRID,1)
    reports=[json.loads((ROOT/('checks/%d-%d.json'%k)).read_text()) for k in GRID]
    rows=sum([c for c,v in reports],[]);stats=sum([v for c,v in reports],[])
    table('reference.csv',rows);table('local_screens.csv',stats)
    print(len(rows),max(u['max_error'] for u in rows),sum(u['argmax_changes'] for u in rows))
    for m in ['Score','Gap','Mass','Rank']:
        print(m,[(x,np.mean([a[x] for a in stats if a['method']==m])) for x in ['mean_k','coverage']])
