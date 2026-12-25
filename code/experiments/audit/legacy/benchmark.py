import csv,time
import study as s,fast,numpy as np
clock=time.perf_counter
code=s.make_ldpc(2048,768,cache_dir='cache')
names=['Full APP','D-APP','AGP','D-AGP']
models={a:s.setup(a/100,100) for a in [60,80,90,100]}
def block(a,i):
    rng=np.random.default_rng([739856,a,i])
    x=s.ldpc_encode(code,rng.integers(256,size=1280))
    assert s.ldpc_check(code,x)
    return x,[s.transmit(row,100,models[a][0],rng) for row in x.reshape(-1,128)]
def decode(a,i,x,words,m):
    mode='agp' if m>=2 else 'full'
    cache={}
    fb=None
    total=iters=0
    for rd in range(1,21):
        t=clock()
        if rd>1:
            if m%2:
                fb=np.sqrt(ext if fb is None else fb*ext)
                fb/=fb.sum(1,keepdims=True)
            else:
                fb=ext
        control=clock()-t if rd>1 else 0
        g,p,prep,app=fast.inner(words,models[a],mode,fb,cache)
        t=clock()
        guess,ok,it,ext=fast.decode(code,g)
        total+=prep+app+control+clock()-t
        iters+=it
        if ok: break
    return a/100,i,names[m],total,rd,iters,int((guess!=x).sum())
x,w=block(100,99)
for m in range(4):print('warmup',decode(100,99,x,w,m))
with open('blocks.csv','w') as f:
    out=csv.writer(f)
    out.writerow(['alpha','block','method','seconds','rounds','iterations','symbol_errors'])
    for i in range(12):
        for j,a in enumerate(np.random.default_rng(400+i).permutation(list(models))):
            x,w=block(int(a),i)
            for k in (0,1,3,2):
                row=decode(a,i,x,w,(k+i+list(models).index(a))%4)
                out.writerow(row)
            f.flush()
            print(i,a,round(row[3],3),row[-1])
