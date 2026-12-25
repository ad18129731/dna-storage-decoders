"""Complete the even-split +20% comparison and test a wider cutoff under -20%."""
from .run import *
from channel_mismatch.models import receiver as archived
def widejob(i):
    cfg=archived(50,90,'low20')
    c=json.loads((ROOT/'low50.json').read_text())
    assert c['q97']==cfg[2]['agp']
    code,_,x,w=sample(50,90,i)
    stamp=old.digest(x,w)
    assert stamp==json.loads(old.path((50,90,i)).read_text())['digest']
    h=decode((code,cfg,x,w),(c['q99'],)*2)
    assert old.digest(x,w)==stamp
    check_path(h)
    return dict(key=[50,90,i,'low20wide'],digest=stamp,methods={'D-AGP':h})
def target():
    assert signature()==json.loads((ROOT/'protocol.json').read_text())
    c=calibrate((50,90,'low20wide',.8,.8,None))
    fname=ROOT/'low50.json'
    if fname.exists():assert json.loads(fname.read_text())==c
    else:save(fname,c)
    requests=[(50,90,i,'low20wide') for i in range(20)]+[(r,a,i,'even120') for i in range(8,20) for r,a in CELLS]
    start=clock()
    with ProcessPoolExecutor(2,mp_context=get_context('spawn'),initializer=install) as pool:
        tasks={}
        for k in requests:
            if not raw(k).exists():
                f=pool.submit(widejob,k[2]) if k[-1]=='low20wide' else pool.submit(job,k)
                tasks[f]=k
        for i,f in enumerate(as_completed(tasks)):
            k=tasks[f];d=f.result()
            if k[-1]=='even120':validate(d,k)
            save(raw(k),d)
            print(i+1,k,[(m,len(h),h[-1]['errors']) for m,h in d['methods'].items()],round(clock()-start,1),flush=True)
    if tasks:save(ROOT/f'targeted_{len(tasks)}.json',dict(workers=2,total_seconds=clock()-start,tasks=len(tasks)))
if __name__=='__main__':target()
