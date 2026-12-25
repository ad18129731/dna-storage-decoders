"""Complete the 2 x 3 comparison of assumed scale and split."""
from .run import *
import csv
def main():
    assert signature()==json.loads((ROOT/'protocol.json').read_text())
    install()
    start=clock()
    with (ROOT/'words.csv').open() as f:
        cuts={int(u['reads']):float(u['cut']) for u in csv.DictReader(f) if u['method']=='D-AGP' and u['profile']=='even80'}
    jobs=0
    for r,a in CELLS:
        cfg=old.receiver(r,a,'low20')
        cp=params(a,.8,.8,.5)
        assert cp['p_ins']==cp['p_del'] and np.isclose(2*cp['p_del'],cfg[0]['p_del']+cfg[0]['p_ins'])
        assert np.array_equal(cp['p_sub'],cfg[0]['p_sub'])
        cfg=cp,make_score(cp),{'agp':cuts[r]}
        for i in range(20):
            k=(r,a,i,'even80')
            if raw(k).exists():
                validate(json.loads(raw(k).read_text()),k);continue
            code,_,x,w=sample(r,a,i)
            d=dict(key=list(k),digest=old.digest(x,w),methods={})
            for m in METHODS[::1 if i%2==0 else -1]:
                cut=cuts[r] if m=='D-AGP' else None
                d['methods'][m]=decode((code,cfg,x,w),(cut,cut))
            assert old.digest(x,w)==d['digest']
            validate(d,k);save(raw(k),d);jobs+=1
            print(r,i,[(m,len(h),h[-1]['errors']) for m,h in d['methods'].items()],round(clock()-start,1),flush=True)
    if jobs:save(ROOT/f'low_{jobs}.json',dict(workers=1,total_seconds=clock()-start,tasks=jobs))
if __name__=='__main__':main()
