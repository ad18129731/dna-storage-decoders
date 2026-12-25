import run as r,fast,time,numpy as np,csv
s=r.s
r.init()
rng=np.random.default_rng(215)
m=r.model(115)
x=s.ldpc_encode(r.code,rng.integers(256,size=1280))
y=[s.transmit(row,100,m[0],rng) for row in x.reshape(-1,128)]
with open('benchmark.csv','w') as f:
 writer=csv.writer(f)
 writer.writerow(['mode','attempt','impl','prep','app','ldpc','iterations','errors','max_prob_diff','max_feedback_diff','hard_disagreements'])
 for mode in ['full','agp']:
    caches=[{},{}]
    feedback=None
    for rd in range(2):
        for i,impl in enumerate(['reference','native']):
            inner,decoder=(s.inner,s.ldpc_decode) if not i else (fast.inner,fast.decode)
            g,p,prep,app=inner(y,m,mode,feedback,caches[i])
            t=time.perf_counter()
            z,ok,it,e=decoder(r.code,g)
            elapsed=time.perf_counter()-t
            if not i:
                prior=p;probs=g;ext=e;guess=z;steps=it
            assert np.allclose(g,probs,atol=1e-9,rtol=1e-8) and np.array_equal(prior>0,p>0)
            row=[mode,rd+1,impl,prep,app,elapsed,it,(x!=z).sum(),np.max(abs(g-probs)),np.max(abs(e-ext)),(z!=guess).sum()]
            writer.writerow(row);f.flush();print(*row,flush=True)
            assert np.array_equal(z,guess) and it==steps
        feedback=r.smooth(ext,feedback,.5)
