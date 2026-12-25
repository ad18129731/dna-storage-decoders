"""Audit candidate suggestions without changing the archived receiver's decisions."""
import csv
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from ldpc_gf256 import GF
from fig14_all.depth import install, sample, fast
from posterior_suite.run import update
from direct_gls.run import fingerprint, path
from tune import keep

ROOT=Path(__file__).resolve().parent
CELLS=((50,95),(100,135))


def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def score_proposals(code,y,gold,chosen,d,ext):
    out={}
    edge=code['edge_var']
    check=code['edge_chk']
    assert np.all(edge==np.arange(4096)//2)
    gf=GF['MUL']
    syn=np.zeros(768,np.int32)
    np.bitwise_xor.at(syn,check,gf[code['coef'],y[edge]])
    assert syn.any()
    out['failed_checks']=int((syn!=0).sum())
    change=gf[code['hinv'],syn[check]]
    suggested=(y[edge]^change).reshape(-1,2)
    assert np.all(gf[code['coef'],change]==syn[check])
    active=(syn[check]!=0).reshape(-1,2)
    locs=np.arange(len(y))
    missing=~chosen[locs,gold]
    out['outside']=int(missing.sum())
    out['wrong_outside']=int((missing & (y!=gold)).sum())
    consensus=active.all(1) & (suggested[:,0]==suggested[:,1])
    out['consensus']=int(consensus.sum())
    out['consensus_correct']=int((consensus & (suggested[:,0]==gold)).sum())
    valid=active & ~chosen[locs[:,None],suggested]
    agree=valid.all(1) & (suggested[:,0]==suggested[:,1])
    # A duplicate suggestion is one extra candidate, regardless of support.
    valid[agree,1]=False
    matched=valid & (suggested==gold[:,None])
    out['any_added']=int(valid.sum())
    out['any_hit']=int(matched.sum())
    out['agreed_added']=int(agree.sum())
    out['agreed_hit']=int((agree & matched[:,0]).sum())
    out['ridge_on_same']=int((agree & (np.where(chosen,np.inf,d).argmin(1)==gold)).sum())
    out['ext_on_same']=int((agree & (np.where(chosen,-np.inf,ext).argmax(1)==gold)).sum())
    return out


def work(key):
    r,a,i=key
    code,cfg,gold,words=sample(*key)
    old=json.loads(path(key).read_text())
    assert old['observations']==fingerprint(gold,words)
    base=old['paths']['Ridge']
    fb=None
    cache={}
    records=[]
    for step,ref in enumerate(base[:-1],1):
        g,p,*_=fast.inner(words,cfg,'agp',fb,cache)
        y,ok,n,e=fast.decode(code,g,20)
        assert (int((y!=gold).sum()),int(ok),n,int((p>0).sum()))==(ref['errors'],ref['ok'],ref['it'],ref['candidates'])
        if ok:break
        fb=update(g,e,fb,True)
        score=cache['d'].reshape(-1,256)-np.log(fb)
        score+=np.logaddexp.reduce(-score,axis=1,keepdims=True)
        next_mask=keep(score,cfg[2]['agp'])
        actual=base[step]
        assert int(next_mask.sum())==actual['candidates']
        results=score_proposals(code,y,gold,next_mask,score,e)
        assert results['outside']==actual['excluded']
        records.append(dict(r=r,alpha=a/100,index=i,after_round=step,errors=ref['errors'],**results))
    return records


if __name__=='__main__':
    keys=[(r,a,i) for i in range(24) for r,a in CELLS]
    with ProcessPoolExecutor(4,mp_context=get_context('spawn'),initializer=install) as pool:
        rows=[row for trial in pool.map(work,keys) for row in trial]
    write('syndrome.csv',rows)
    for step in ('first','later','last_few_errors','all'):
        group=[u for u in rows if (step=='first' and u['after_round']==1)
                            or (step=='later' and u['after_round']>1)
                            or (step=='last_few_errors' and u['errors']<100)
                            or step=='all']
        if not group:continue
        print(step,len(group),{k:sum(z[k] for z in group) for k in list(group[0])[4:]})
