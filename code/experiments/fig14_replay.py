"""Compare a failed trajectory's first two rounds to the local NumPy reference."""
import csv
import numpy as np
import study as s, fast
from channel_sim import channel_params
with open('fig14/trials.csv') as f:
    row=min((r for r in csv.DictReader(f) if r['a100']=='110' and int(r['errors'])>0),key=lambda r:int(r['index']))
i=int(row['index'])
print('alpha 1.10, block',i)
code=s.make_ldpc(2048,768,2,seed=0,cache_dir='cache')
rng=np.random.default_rng([0,110,i])
cp=channel_params(1,1.1,128)
x=s.ldpc_encode(code,rng.integers(256,size=1280))
words=[s.transmit(row,100,cp,rng) for row in x.reshape(-1,128)]
fb=None
for rd in [1,2]:
    g,p,_,_=fast.inner(words,(cp,None,None),'full',fb)
    h=np.vstack([s.app_calc(w,s.W41,prior,cp['p_ins'],cp['p_del'],cp['Dmin'],cp['Dmax'],cp['p_sub']) for w,prior in zip(words,p.reshape(16,128,256))])
    print('round',rd,'same incoming prior, max APP difference',abs(g-h).max(),'MAP disagreements',np.sum(g.argmax(1)!=h.argmax(1)))
    a,ok,it,fb=fast.decode(code,g,20)
    b,valid,k,ext=s.ldpc_decode(code,h,20)
    print('LDPC iterations',it,k,'disagreements',np.sum(a!=b),'symbol errors',np.sum(a!=x),np.sum(b!=x),'max feedback difference',abs(fb-ext).max())
