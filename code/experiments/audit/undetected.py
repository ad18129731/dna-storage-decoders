"""Replay all wrong-but-valid outputs and verify checks by polynomial products."""
import csv, numpy as np
import fast, study as s
from functools import lru_cache
code=s.make_ldpc(2048,768,2,0,'cache')
@lru_cache(None)
def model(a):return s.setup(a/100,100)
def syndrome(y):
    syn=np.zeros(768,int)
    for j,c,h in zip(code['edge_var'],code['edge_chk'],code['coef']):
        x=int(y[j]); h=int(h)
        for i in range(8):
            if h & (1<<i):syn[c]^=x
            x<<=1
            if x>255:x^=285
    return syn
with open('posterior/blocks.csv') as f:cases=[r for r in csv.DictReader(f) if int(r['errors']) and int(r['syndrome_zero'])]
assert len(cases)==5
for row in cases:
    a,i=int(row['a100']),int(row['index'])
    assert row['method']=='AGP'
    rng=np.random.default_rng([481203,a,i])
    sent=s.ldpc_encode(code,rng.integers(256,size=1280))
    w=[s.transmit(x,100,model(a)[0],rng) for x in sent.reshape(-1,128)]
    fb=None
    for rd in range(1,21):
        g,*_=fast.inner(w,model(a),'agp',fb)
        y,ok,it,e=fast.decode(code,g)
        if ok:break
        fb=e*np.maximum(g,1e-12)
        fb/=fb.sum(1,keepdims=True)
    assert ok and rd==int(row['rounds']) and (sent!=y).sum()==int(row['errors'])
    assert not syndrome(y).any() and not syndrome(sent).any() and not syndrome(y^sent).any()
    info=int(np.sum(y[code['nonpiv']]!=sent[code['nonpiv']]))
    assert info>0
    print('alpha',a/100,'index',i,'round',rd,'codeword / payload errors',int(row['errors']),info,'independent syndrome zero',flush=True)
