from pathlib import Path
import csv, math, statistics
from collections import Counter
base=Path(__file__).parent
def read(name):
    with (base/name).open() as f:return list(csv.DictReader(f))
def key(r):return (int(r['a100']),int(r['index']))
orig={key(r):r for r in read('../trials.csv')}
pairs={key(r):r for r in read('paired.csv')}
assert len(orig)==500 and len(pairs)==82
assert set(pairs)=={k for k,r in orig.items() if int(r['rounds'])>1}
for k,r in pairs.items():
    for before,after in zip(('errors','syndrome_zero','rounds','iterations'),('ext_errors','ext_parity','ext_rounds','ext_iterations')):
        assert orig[k][before]==r[after],(k,before)
    assert r['post_path'].split()[0]==r['ext_path'].split()[0]
    assert int(r['post_errors']) or int(r['post_parity'])
fail=[r for r in pairs.values() if int(r['original_errors'])]
assert len(fail)==51
print('Posterior recovery by round',Counter(int(r['post_rounds']) for r in fail if not int(r['post_errors'])))
print('Remaining failures',[(key(r),r['post_errors']) for r in fail if int(r['post_errors'])])
print('Recovered by extrinsic',sum(int(r['ext_errors'])==0 for r in fail))
print('Mean rounds on 51',statistics.mean(int(r['post_rounds']) for r in fail))
def interval(n,k):
    def invert(j,target):
        lo,hi=0.,1.
        for _ in range(58):
            p=(lo+hi)/2
            s=math.fsum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(j+1))
            if s>target:lo=p
            else:hi=p
        return (lo+hi)/2
    return invert(k-1,.975) if k else 0.,invert(k,.025) if k<n else 1.
with (base/'summary.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow('alpha blocks original_failures posterior_rescues posterior_new_failures posterior_failures extrinsic_bler posterior_bler posterior_low95 posterior_high95 paper_approx'.split())
    for ref in read('../paper.csv')[:5]:
        a=float(ref['alpha'])
        sub=[r for k,r in pairs.items() if k[0]==round(a*100)]
        n=sum(k[0]==round(a*100) for k in orig)
        assert n==100
        old=sum(int(r['ext_errors'])>0 for r in sub)
        gain=sum(int(r['ext_errors'])>0 and int(r['post_errors'])==0 for r in sub)
        loss=sum(int(r['ext_errors'])==0 and int(r['post_errors'])>0 for r in sub)
        new=old-gain+loss
        row=[a,n,old,gain,loss,new,old/n,new/n,*interval(n,new),float(ref['paper_bler_approx'])]
        print(row)
        w.writerow(row)
