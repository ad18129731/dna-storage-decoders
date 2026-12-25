"""Paired replay of all blocks that used feedback in the local Figure 14 run."""
import csv
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import figure14_run as base
from channel_sim import channel_params
import fast,study as s
root=Path('fig14/feedback')
def run(row):
    a,i=int(row['a100']),int(row['index'])
    rng=np.random.default_rng([0,a,i])
    cp=channel_params(1,a/100,128)
    code=base.code
    x=s.ldpc_encode(code,rng.integers(256,size=1280))
    assert s.ldpc_check(code,x)
    words=[s.transmit(r,100,cp,rng) for r in x.reshape(-1,128)]
    cache={}
    def step(fb):
        g,_,_,_=fast.inner(words,(cp,None,None),'full',fb,cache)
        guess,ok,it,ext=fast.decode(code,g,20)
        assert np.isfinite(ext).all() and (ext>0).all()
        return g,guess,ok,it,ext
    first=step(None)
    assert not first[2]
    result=[a,i,int(row['errors'])]
    curves=[]
    for mode in ['extrinsic','posterior']:
        g,guess,ok,it,ext=first
        errors=[int(np.count_nonzero(guess!=x))]
        total=it
        while not ok and len(errors)<20:
            fb=ext
            if mode=='posterior':
                # Match kernels.cpp's decoder input floor. Row normalization cancels.
                fb=np.maximum(g,1e-12)*ext
                fb/=fb.sum(axis=1,keepdims=True)
                assert np.array_equal(fb.argmax(1),guess)
            g,guess,ok,it,ext=step(fb)
            total+=it
            errors.append(int(np.count_nonzero(guess!=x)))
        result.extend([errors[-1],int(ok),len(errors),total])
        curves.append(' '.join(map(str,errors)))
    return result+curves
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    with open('fig14/trials.csv') as f: rows=list(csv.DictReader(f))
    jobs=[r for r in rows if int(r['rounds'])>1]
    assert len(jobs)==82 and sum(int(r['errors'])>0 for r in jobs)==51
    jobs.sort(key=lambda r:(int(r['errors'])==0,int(r['index'])))
    out=root/'paired.csv'
    if out.exists():
        with out.open() as f: done={(r['a100'],r['index']) for r in csv.DictReader(f)}
        jobs=[r for r in jobs if (r['a100'],r['index']) not in done]
    with out.open('a') as f,get_context('spawn').Pool(5,initializer=base.init) as pool:
        w=csv.writer(f)
        if not f.tell():w.writerow('a100 index original_errors ext_errors ext_parity ext_rounds ext_iterations post_errors post_parity post_rounds post_iterations ext_path post_path'.split())
        for j,r in enumerate(pool.imap_unordered(run,jobs),1):
            w.writerow(r); f.flush()
            print(j,r[:11],flush=True)
