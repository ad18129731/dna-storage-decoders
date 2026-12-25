"""Retrospective, deterministic threshold selection on archived blocks (not a blinded test)."""
from .archive import load, ROOT, OUT
from collections import defaultdict
import json, csv, itertools, math
def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    bydepth=load()
    fitted=[];results=[];summary=[]
    metrics=defaultdict(list)
    for r,byalpha in bydepth.items():
        train=[];test=[]
        if r==50:
            for a,rows in byalpha.items():
                train.extend((a,row) for row in rows[:50])
                test.extend((a,row) for row in rows[50:])
        else:
            for f in sorted((ROOT/'cutoff_depth/search').glob(f'{r}-*.json')):
                v=json.loads(f.read_text())
                if v['extra']:continue
                rec={}
                for key,m in [('97/99.9','TwoStage'),('99.9/99.9','Wide')]:
                    h=v['paths'][key]
                    rec[m]=(int(h[-1][1]>0),int(h[-1][1]>0 and h[-1][2]),len(h),sum(t[0] for t in h))
                train.append((v['key'][1],rec))
            assert len(train)==12*len(byalpha)
            test=[(a,row) for a,rows in byalpha.items() for row in rows]
        scales=sorted(byalpha)
        # Number of lowest-noise cells assigned to Wide, or vice versa.
        def choose(a,i,reverse):
            return 'Wide' if (scales.index(a)<i)!=reverse else 'TwoStage'
        def est(i,reverse):
            selected=[v[choose(a,i,reverse)] for a,v in train]
            return sum(v[0] for v in selected),sum(v[3] for v in selected)
        for name,choices in [('Constant',[(0,False),(len(scales),False)]),
                             ('Decreasing',[(i,False) for i in range(len(scales)+1)]),
                             ('Increasing',[(i,True) for i in range(len(scales)+1)]),
                             ('Either',list(itertools.product(range(len(scales)+1),[False,True]))),
                             ('TwoStage',[(0,False)]),('Wide',[(0,True)])]:
            k,rev=min(choices,key=lambda p:est(*p))
            arr=[v[choose(a,k,rev)] for a,v in test]
            cols=[a/100 for a in scales if choose(a,k,rev)=='Wide']
            fitted.append(dict(r=r,method=name,wide_at=' '.join(map(str,cols)),train_n=len(train),train_fail=est(k,rev)[0],
                train_s=est(k,rev)[1],test_n=len(arr),test_fail=sum(z[0] for z in arr),test_s=sum(z[3] for z in arr)))
            metrics[name].extend(arr)
    for m,arr in metrics.items():
        assert len(arr)==1560
        ref=metrics['TwoStage']
        summary.append(dict(method=m,n=len(arr),failed=sum(z[0] for z in arr),undetected=sum(z[1] for z in arr),
             seconds=sum(z[3] for z in arr),time_ratio=sum(z[3] for z in arr)/sum(z[3] for z in ref),mean_rounds=sum(z[2] for z in arr)/len(arr)))
    save('split_rules.csv',fitted);save('split_results.csv',summary)
    print(*summary,sep='\n')
if __name__=='__main__':main()
