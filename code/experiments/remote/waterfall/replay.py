"""Replay real prior study blocks through four rounds with native kernels."""
import run as r, fast, numpy as np, json,csv
s=r.s
r.init()
results=[]
for a,i in [(100,0),(105,0),(110,0),(115,0),(120,0),(120,4)]:
    orig=json.load(open(f'reference/{a}_{i}.json'))
    rng=np.random.default_rng(orig['seed'])
    x=s.ldpc_encode(r.code,rng.integers(256,size=1280))
    model=r.model(a)
    words=[s.transmit(row,100,model[0],rng) for row in x.reshape(-1,128)]
    for mode,w in [('full',1.),('full',.5),('agp',.5)]:
        prev=orig['runs'][f'{mode}_{w}']
        fb=None
        cache={}
        steps=[]
        for j in range(4):
            g,p,_,_=fast.inner(words,model,mode,fb,cache)
            z,ok,it,ext=fast.decode(r.code,g)
            steps.append((int((z!=x).sum()),it))
            if ok:break
            fb=r.smooth(ext,fb,w)
        ref=[(z['errors'],z['iterations']) for z in prev]
        print(a,i,mode,w,ref,steps,flush=True)
        results.append([a,i,mode,w,ref,steps,ref==steps, (ref[-1][0]==0)==(steps[-1][0]==0)])
with open('replay.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow(['scale100','unit','mode','lambda','reference','native','same_counts','same_outcome'])
    writer.writerows(results)
