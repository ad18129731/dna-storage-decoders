"""Join posterior, extrinsic and previously recorded uninterrupted LDPC results."""
import csv
from statistics import mean
from .run import ROOT, posterior, MAIN, LOW, COUNT, METHODS
from .analyze import write


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def paired():
    old=records(posterior.ROOT/'blocks.csv')
    new=records(ROOT/'blocks.csv')
    control=records(posterior.ROOT/'continuous.csv')
    def by_key(data):
        out={(r['digest'],r['method']):r for r in data}
        assert len(out)==len(data)
        return out
    p=by_key(old)
    e=by_key(new)
    c={r['digest']:r for r in control}
    assert len(c)==len(control)
    assert set(p)==set(e)
    joined=[]
    for k,v in e.items():
        u=p[k]
        for field in ('cohort','r','alpha','index','method','digest','first_errors',
                      'first_accuracy','first_confidence','first_loss','first_failed'):
            assert u[field]==v[field],(k,field)
        info={field:v[field] for field in ('cohort','r','alpha','index','method','digest')}
        for label,source in [('posterior',u),('extrinsic',v)]:
            for name in ['failed','errors','rounds','iterations','confidence','accuracy','loss','total_s']:
                info[label+'_'+name]=float(source[name]) if name in ('confidence','accuracy','loss','total_s') else int(source[name])
        info.update(first_failed=int(v['first_failed']),first_errors=int(v['first_errors']),
                    first_confidence=float(v['first_confidence']),first_accuracy=float(v['first_accuracy']),
                    first_s=float(v['first_s']),first_loss=float(v['first_loss']))
        baseline=c.get(v['digest']) if v['method']=='Ridge' else None
        if baseline:
            for field in ('r','alpha','index','first_errors'):
                assert baseline[field]==v[field]
            assert int(baseline['damped_errors'])==int(u['errors'])
        info['continuous_failed']=int(int(baseline['continuous_errors'])>0) if baseline else ''
        info['continuous_iterations']=int(baseline['continuous_iterations']) if baseline else ''
        joined.append(info)
    assert sum(b['continuous_failed']!='' for b in joined)==len(c)
    write('matched.csv',joined)
    return joined


def summarize(group,r,a,m,rows):
    n=len(rows)
    out=dict(cohort=group,r=r,alpha=a,method=m,blocks=n)
    for label in ('first','posterior','extrinsic'):
        out[label+'_failures']=sum(row[label+'_failed'] for row in rows)
        out[label+'_bler']=out[label+'_failures']/n
        for name in ('errors','confidence','accuracy','loss'):
            out[label+'_'+name]=mean(b[label+'_'+name] for b in rows)
        out[label+'_seconds']=sum(b[label+('_s' if label=='first' else '_total_s')] for b in rows)
    for base in ('posterior','continuous'):
        matched=rows if base=='posterior' else [z for z in rows if z['continuous_failed']!='']
        if base=='continuous':
            out['continuous_n']=len(matched)
            out['continuous_failures']=sum(z['continuous_failed'] for z in matched) if matched else ''
            out['extrinsic_failures_in_control']=sum(z['extrinsic_failed'] for z in matched) if matched else ''
        out['gained_vs_'+base]=(sum(z[base+'_failed']>z['extrinsic_failed'] for z in matched)
                               if matched else '')
        out['lost_vs_'+base]=(sum(z[base+'_failed']<z['extrinsic_failed'] for z in matched)
                             if matched else '')
    assert out['posterior_failures']-out['extrinsic_failures']==out['gained_vs_posterior']-out['lost_vs_posterior']
    return out


def main():
    joined=paired()
    stats=[]
    for cohort,cells,methods in [('main',MAIN,METHODS),('low',LOW,['Ridge'])]:
        for r,a in [(r,a/100) for r,a in cells]+[('both','all')]:
            for m in methods:
                rows=[b for b in joined if b['cohort']==cohort and b['method']==m
                      and (a=='all' or (int(b['r']),float(b['alpha']))==(r,a))]
                assert len(rows)==COUNT*(len(cells) if a=='all' else 1)
                d=summarize(cohort,r,a,m,rows)
                stats.append(d)
                if cohort=='low' or a=='all':
                    print(cohort,r,a,m,'first,post,ext failures',d['first_failures'],
                          d['posterior_failures'],d['extrinsic_failures'],'gained/lost',d['gained_vs_posterior'],
                          d['lost_vs_posterior'],'seconds',round(d['extrinsic_seconds'],2))
    write('comparison.csv',stats)


if __name__=='__main__':main()
