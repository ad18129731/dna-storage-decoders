"""Build a de-duplicated archive of fixed-protocol results for the paper."""
from pathlib import Path
from collections import Counter,defaultdict
import json,csv,shutil,math
P=Path(__file__).resolve().parent
R=P.parent
D=P/'ieee'/'data'
def read(f):
    with (R/f).open() as a:return list(csv.DictReader(a))
def write(f,rows):
    with (D/f).open('w',newline='') as a:
        w=csv.DictWriter(a,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
main={}
stages=[]
allrows=[]
def put(arm,x,stream,seed,depth):
    r=int(depth)
    a=round(100*float(x['alpha']))
    i=int(x['index'])
    m=x['method']
    row=dict(cohort=arm,matrix_seed=seed,stream=stream,r=r,alpha=a/100,index=i,method=m,seconds=float(x['seconds']),
        rounds=int(x['rounds']),iterations=int(x['iterations']),errors=int(x['errors']),parity=int(x['syndrome_zero']))
    assert row['seconds']>0 and 1<=row['rounds']<=20 and (row['parity'] or row['errors']>0)
    assert 20*(row['rounds']-1)<row['iterations']<=20*row['rounds']
    key=stream,r,a,i,m
    if key in main:
        z=main[key]
        assert all(z[k]==v for k,v in row.items() if k!='cohort')
        return
    main[key]=row
    allrows.append(row)
for x in read('fig14_all/blocks.csv'):
    assert x['feedback']=='posterior' and x['matrix_seed']=='0'
    put('main',x,481203,0,x['r'])
assert len(main)==23600
for table in ['posterior_waterfall/blocks.csv','posterior_suite/blocks.csv']:
    for x in read(table):
        assert x['feedback']=='posterior'
        s=int(x['stream'])
        put({481203:'main',739856:'low-pilot',0:'grid-pilot'}[s],x,s,int(x['matrix_seed']),100)
assert len(main)==23600+4*548
for x in read('cutoff_depth/blocks.csv'):
    if x['policy'] not in ('D-APP','97/97'):continue
    assert int(x['index'])>=100
    x.update(method='D-APP' if x['policy']=='D-APP' else 'D-AGP',errors=x['wrong_symbols'],syndrome_zero=x['parity'])
    put('independent',x,481203,0,x['r'])
assert len(main)==28112
write('posterior.csv',allrows)
for f in sorted((R/'fig14_all/shallow').glob('*-*-*.json')):
    d=json.loads(f.read_text())
    r,a,i=d['r'],d['a100'],d['index']
    for m in ('D-APP','D-AGP'):
        h=d['paths'][m]
        total=sum(u['seconds'] for u in h)
        b=main[481203,r,a,i,m]
        assert math.isclose(total,b['seconds']) and len(h)==b['rounds'] and h[-1]['errors']==b['errors']
        stages.append(dict(r=r,alpha=a/100,index=i,method=m,first_s=h[0]['seconds'],retry_s=total-h[0]['seconds'],
                          **{k+'_s':sum(u[k] for u in h) for k in ['prep','app','ldpc','feedback']}))
assert len(stages)==7800
write('stages.csv',stages)
for f in ['paper/original_summary.csv','paper/original_stages.csv','paper/original_paired.csv','audit/paired.csv','fig14_all/reference.csv','fig14_all/depth_checks.csv','posterior_waterfall/paired.csv','summary.csv']:
    dest={'audit/paired.csv':'feedback_audit.csv','posterior_waterfall/paired.csv':'waterfall_paired.csv','summary.csv':'low_extrinsic.csv'}.get(f,Path(f).name)
    shutil.copyfile(R/f,D/dest)
s=(P/'evidence/early_studies.md').read_text()
(D/'pilot.md').write_text('# Four-round exploratory studies\n\nHistorical aggregate results with extrinsic feedback.\n\n'+s[s.index('## Study design'):])
print(Counter(row['cohort'] for row in allrows))
