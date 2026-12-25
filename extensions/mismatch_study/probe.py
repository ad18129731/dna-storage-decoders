"""Paired independent 128-symbol words, with no LDPC decoding or feedback."""
from .run import *
from fig14_all.depth import fast
from app_calc import app_calc
from tune import keep
import csv
N=32
SEED=98541021
# All changes are receiver-side. Columns multiply insertion, deletion and substitution.
MODELS={'all'+str(z):(z/100,)*3 for z in [80,90,95,100,105,110,120]}
for z in [80,120]:
    for p,mask in [('ins',(1,0,0)),('del',(0,1,0)),('indel',(1,1,0)),('sub',(0,0,1))]:
        MODELS[p+str(z)]=tuple(z/100 if x else 1. for x in mask)
for z in [80,100,120]:
    MODELS['even'+str(z)]=(z/100*57/34,z/100*57/80,z/100)
def write(f,rows):
    with (ROOT/f).open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
def job_probe(key):
    r,a,name=key
    mi,md,ms=MODELS[name]
    true=s.channel_params(1,a/100,128)
    if name.startswith('even'): cp=params(a,ms,ms,.5)
    elif mi==md: cp=params(a,mi,ms)
    else:
        cp=params(a,1.,ms)
        cp.update(p_ins=true['p_ins']*mi,p_del=true['p_del']*md)
    assert np.allclose([cp['p_ins'],cp['p_del']],[true['p_ins']*mi,true['p_del']*md])
    assert np.allclose(cp['p_sub'],np.eye(4)+ms*(true['p_sub']-np.eye(4)))
    f=make_score(cp)
    rng=np.random.default_rng([70311,r,a]);d=[]
    for _ in range(48):
        x=rng.integers(256,size=128); y=s.transmit(x,r,cp,rng)
        d.extend(f(y)[np.arange(128),x])
    cut,wide=map(float,np.quantile(d,[.97,.99]))
    if name in PROFILES:assert cut==receiver(r,a,name)[2]['agp']
    if name in ['all80','all100','all120','even100']:
        label={'all80':'low20','all100':'matched','all120':'high20','even100':'equal_indels'}[name]
        ref=next(u for u in json.loads((ROOT.parent/'channel_mismatch/protocol.json').read_text())['models'] if u['reads']==r and u['profile']==label)
        assert cut==ref['q97']
    rows=[];checks=[]
    for i in range(N):
        rng=np.random.default_rng([SEED,r,a,i])
        x=rng.integers(256,size=128);y=s.transmit(x,r,true,rng)
        stamp=old.digest(x,[y])
        vals=f(y)
        cache={'d':vals[None,:,:]}
        for m in (['D-AGP','D-APP','Q99'] if name in ('all80','all100','all120') else METHODS):
            mode='full' if m=='D-APP' else 'agp'
            c=wide if m=='Q99' else cut
            g,p,*_=fast.inner([y],(cp,f,{'agp':c}),mode,cache=cache)
            mask=keep(vals,c) if mode=='agp' else np.ones_like(g,dtype=bool)
            assert np.array_equal(mask,p>0)
            if i==0 and name in [*PROFILES,'all80','all100','all120']:
                prior=mask/mask.sum(1,keepdims=True)
                ref=app_calc(y,s.W41,prior,cp['p_ins'],cp['p_del'],cp['Dmin'],cp['Dmax'],cp['p_sub'])
                if mode=='agp':
                    ref*=mask;ref/=ref.sum(1,keepdims=True)
                    nc=(~mask).sum(1,keepdims=True)
                    ref=np.where(mask,ref*np.where(nc>0,.99,1.),.01/np.maximum(1,nc))
                assert np.allclose(ref,g,atol=1e-8,rtol=1e-7)
                checks.append(dict(reads=r,alpha=a/100,profile=name,method=m,max_diff=np.max(abs(ref-g)),disagree=np.sum(ref.argmax(1)!=g.argmax(1))))
            gx=g[np.arange(128),x]
            rows.append(dict(reads=r,alpha=a/100,profile=name,method=m,index=i,digest=stamp,mi=mi,md=md,ms=ms,cut=c if mode=='agp' else '',nll=-np.log(np.maximum(gx,1e-12)).mean(),ser=(g.argmax(1)!=x).mean(),miss=(~mask[np.arange(128),x]).mean(),k=mask.sum(1).mean(),brier=(1+(g*g).sum(1)-2*gx).mean(),confidence=g.max(1).mean()))
    return rows,checks
def main_probe():
    assert __debug__
    rows=[];checks=[];t=clock()
    with ProcessPoolExecutor(2,mp_context=get_context('spawn'),initializer=install) as pool:
        tasks=[pool.submit(job_probe,(r,a,p)) for p in MODELS for r,a in CELLS]
        for i,f in enumerate(as_completed(tasks)):
            rr,cc=f.result();rows.extend(rr);checks.extend(cc)
            print(i+1,rr[0]['reads'],rr[0]['profile'],round(clock()-t,2),flush=True)
    for r,a in CELLS:
        for i in range(N):assert len({u['digest'] for u in rows if u['reads']==r and u['index']==i})==1
    key=lambda u:(u['reads'],u['profile'],u['method'],u.get('index',0))
    write('words.csv',sorted(rows,key=key));write('checks.csv',sorted(checks,key=key))
    print('checks',len(checks),max(t['max_diff'] for t in checks),sum(t['disagree'] for t in checks))
if __name__=='__main__':main_probe()
