from pathlib import Path
import csv, math, statistics as st
from collections import Counter
def rows(path):
    with open(path) as f:return list(csv.DictReader(f))
def table(path,n,*keys):
    r=rows(path)
    t={tuple(x[k] for k in keys):x for x in r}
    assert len(t)==len(r)==n
    return t
def valid(r):
    n,it,ok,e=(int(r[k]) for k in ('rounds','iterations','syndrome_zero','errors'))
    assert 1<=n<=20 and (n-1)*20<it<=20*n
    assert e or ok
    assert ok or n==20 and it==400
    if 'seconds' in r:assert 0<float(r['seconds'])<math.inf
def eq(r,x,keys):
    for k in keys.split():assert r[k]==x[k],(r,x,k)
orig=table('fig14/trials.csv',500,'a100','index')
paired=table('fig14/feedback/paired.csv',82,'a100','index')
p=table('posterior/blocks.csv',1600,'a100','index','method')
audit=table('audit/replay.csv',384,'a100','index','method','feedback')
for r in list(orig.values())+list(p.values())+list(audit.values()): valid(r)
assert set(paired)=={k for k,r in orig.items() if int(r['rounds'])>1}
for k,r in paired.items():
    for src,dst in zip(['ext_errors','ext_parity','ext_rounds','ext_iterations'],['errors','syndrome_zero','rounds','iterations']):
        assert orig[k][dst]==r[src]
    assert r['post_errors']=='0' and r['post_parity']=='1'
assert sum(int(r['errors'])>0 for r in orig.values())==51
assert sorted(Counter(r['a100'] for r in orig.values()).values())==[100]*5
print('500 pilot records, 82 retried pairs, all 51 extrinsic failures verified against saved outcomes.')
methods=['Full APP','D-APP','AGP','D-AGP']
for a in ['105','110','115','120']:
    for i in map(str,range(100)):
        group=[p[a,i,m] for m in methods]
        assert sorted(int(r['order']) for r in group)==[1,2,3,4]
        for b,c in [group[:2],group[2:]]:eq(b,c,'first_errors first_iterations')
    for m in methods:
        assert sorted(Counter(p[a,str(i),m]['order'] for i in range(100)).values())==[25]*4
for row in rows('posterior/summary.csv'):
    sub=[r for (a,i,m),r in p.items() if m==row['method'] and (row['alpha']=='all' or int(a)==round(float(row['alpha'])*100))]
    assert len(sub)==int(row['n'])
    assert sum(int(r['errors'])>0 for r in sub)==int(row['errors'])
    assert math.isclose(sum(float(r['seconds']) for r in sub),float(row['total_s']))
    assert sum(int(r['errors'])>0 and int(r['syndrome_zero'])==1 for r in sub)==int(row['undetected_errors'])
print('1600 posterior rows, BLER, summed seconds, parity-valid errors, balanced order and first-round checks OK')
for (a,i,m,rule),r in audit.items():
    eq(r,p[a,i,m],'first_errors first_iterations')
    if rule=='posterior':eq(r,p[a,i,m],'errors syndrome_zero iterations rounds')
print('192/192 recomputed posterior endpoints match. All 384 branches have matching first rounds.')
with open('audit/paired.csv','w') as f:
    w=csv.writer(f)
    w.writerow('alpha method n ext_errors post_errors rescued lost ext_rounds post_rounds'.split())
    for scale in ('105','110','115','120','all'):
        for m in methods:
            keys=[k[:3] for k in audit if k[2:]==(m,'extrinsic') and (k[0]==scale or scale=='all')]
            a,b=([audit[k+(rule,)] for k in keys] for rule in ('extrinsic','posterior'))
            e={k for k,r in zip(keys,a) if int(r['errors'])}
            h={k for k,r in zip(keys,b) if int(r['errors'])}
            res=[scale,m,len(keys),len(e),len(h),len(e-h),len(h-e),*[round(st.mean(int(r['rounds']) for r in sub),3) for sub in (a,b)]]
            w.writerow(res)
            print(*res)
