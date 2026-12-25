"""Reproduce fixed-protocol tables and matched intervals from the included records."""
from collections import defaultdict, Counter
from pathlib import Path
from math import comb,fsum
import csv
import numpy as np
D=Path(__file__).resolve().parent/'data'
M=['Full APP','D-APP','AGP','D-AGP']
def read(f):
    with (D/f).open() as h:return list(csv.DictReader(h))
def write(f,rows):
    with (D/f).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def run():
    groups=defaultdict(lambda:defaultdict(dict))
    for x in read('posterior.csv'):
        r,a,i=int(x['r']),round(100*float(x['alpha'])),int(x['index'])
        cohort=x['cohort']
        names=[cohort]
        if cohort=='main':
            names.append(f'cell-{r}-{a:03d}')
            if r<100 or 90<=a<=120:
                names+=['grid',f'depth-{r}']
                if r>50:names.append('grid60plus')
            if r==100 and a<=100:names.append('low100')
            if r==100 and a>=105:names.append('waterfall')
        if cohort=='independent':
            names.append(f'check-{r}')
            if i<120:names.append('balanced')
        for k in names:
            block=groups[k][r,a,i]
            assert x['method'] not in block
            block[x['method']]=x
    assert [len(groups[k]) for k in ['main','waterfall','grid','low100','independent','grid60plus']]==[5900,700,4600,1300,1160,3800]
    assert len(set(groups['grid'])&set(groups['waterfall']))==400
    assert len(groups['grid'].keys()&groups['low100'].keys())==300
    assert not set(groups['independent'])&set(groups['main'])
    totals=[];pair=[]
    for label,data in sorted(groups.items()):
        ms=[m for m in M if m in next(iter(data.values()))]
        assert all(set(b)==set(ms) for b in data.values())
        keys=sorted(data)
        n=len(keys)
        rows={m:[data[k][m] for k in keys] for m in ms}
        for m,s in rows.items():
            errors=sum(int(b['errors'])>0 for b in s)
            t=fsum(float(b['seconds']) for b in s)
            totals.append(dict(cohort=label,method=m,n=n,failed=errors,bler=errors/n,seconds=t,mean_s=t/n,
                 mean_rounds=sum(int(b['rounds']) for b in s)/n,mean_iterations=sum(int(b['iterations']) for b in s)/n,
                 retried=sum(int(b['rounds'])>1 for b in s),undetected=sum(int(b['errors'])>0 and int(b['parity'])==1 for b in s)))
        if label.startswith('cell') or label=='main': continue
        x,y=rows['D-APP'],rows['D-AGP']
        gain=sum(int(i['errors'])>0 and int(j['errors'])==0 for i,j in zip(x,y))
        loss=sum(int(i['errors'])==0 and int(j['errors'])>0 for i,j in zip(x,y))
        disc=gain+loss
        p=min(1.,2*sum(comb(disc,j) for j in range(min(gain,loss)+1))/2**disc)
        b=np.array([[float(i['seconds']),float(j['seconds']),int(int(j['errors'])>0)-int(int(i['errors'])>0)] for i,j in zip(x,y)])
        rng=np.random.default_rng(73641)
        boot=np.zeros((5000,3))
        pos=0
        for k in Counter(key[:2] for key in keys).values():
            boot+=rng.multinomial(k,[1/k]*k,size=len(boot))@b[pos:pos+k]
            pos+=k
        speed=b[:,0].sum()/b[:,1].sum()
        slo,shi=np.quantile(boot[:,0]/boot[:,1],[.025,.975])
        blo,bhi=np.quantile(boot[:,2]/n,[.025,.975])
        pair.append(dict(cohort=label,n=n,rescued=gain,lost=loss,exact_p=p,speedup=speed,lo95=slo,hi95=shi,
                    delta=(loss-gain)/n,delta_lo=blo,delta_hi=bhi))
        print(label,n,gain,loss,*[round(a,4) for a in (p,speed,slo,shi,blo,bhi)])
    write('totals.csv',totals)
    write('paired.csv',pair)
    for name,z in groups.items():
        if name=='waterfall':
            for row in read('waterfall_paired.csv'):
                if row['group']=='all' and row['alternative']=='D-AGP':
                    base=row['baseline']
                    assert sum(int(b[base]['errors'])>0 and int(b['D-AGP']['errors'])==0 for b in z.values())==int(row['rescued'])
    for r in [50,60,70,80,90]:
        print(r,end=' ')
        for m in M[1::2]:
            s=[u for u in read('stages.csv') if int(u['r'])==r and u['method']==m]
            print(m,*[round(fsum(float(u[k+'_s']) for u in s),1) for k in ('first','retry','prep','app','ldpc')],end='  ')
        print()
    assert len([q for q in totals if q['cohort'].startswith('cell-')])==236
if __name__=='__main__':run()
