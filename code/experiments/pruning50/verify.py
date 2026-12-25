"""Independent cross-checks of table totals and the opt-in depth rule."""
import csv
from collections import defaultdict
import json
from math import isclose
from . import ROOT
from . import run, depth_check
from .depth_rule import adaptive_config
from fig14_all.depth import sample, install
from posterior_suite.run import family


def rows(name):
    with (ROOT/name).open(newline='') as f:
        return list(csv.DictReader(f))


def verify():
    if not __debug__:raise RuntimeError('Enable assertions')
    sections=defaultdict(dict)
    blocks=rows('blocks.csv')
    assert len(blocks)==10300
    for b in blocks:
        r,m,alpha=int(b['r']),b['method'],b['alpha']
        ident=(alpha,int(b['index']))
        groups=[alpha]
        if r==50:
            groups+=['all','0.60-0.85' if float(alpha)<.90 else '0.90-0.95']
        if alpha in ('0.90','0.95'):groups.append('common')
        assert isclose(float(b['seconds']),float(b['first_s'])+float(b['retry_s']))
        assert int(b['failed'])==int(int(b['errors'])!=0)
        for a in groups:
            d=sections[r,a,m]
            assert ident not in d
            d[ident]=b
    indexed={}
    for s in rows('summary.csv')+rows('transfer.csv'):
        r,a,m=int(s['r']),s['alpha'],s['method']
        d=sections[r,a,s['measured_as']]
        indexed[r,a,m]=d
        assert len(d)==int(s['blocks']) and len(d)>0
        assert sum(int(v['failed']) for v in d.values())==int(s['failures'])
        assert isclose(float(s['bler']),int(s['failures'])/len(d))
        assert isclose(float(s['total_s']),sum(float(v['seconds']) for v in d.values()))
        assert isclose(float(s['mean_rounds']),sum(int(v['rounds']) for v in d.values())/len(d))
        assert int(s['blocks_retried'])==sum(int(v['rounds'])>1 for v in d.values())
    for p in rows('paired.csv'):
        r,a=int(p['r']),p['alpha']
        x=indexed[r,a,p['baseline']]
        y=indexed[r,a,p['method']]
        assert x.keys()==y.keys()
        fx={k for k in x if int(x[k]['failed'])}
        fy={k for k in y if int(y[k]['failed'])}
        assert (len(fx-fy),len(fy-fx),len(fx&fy))==tuple(int(p[k]) for k in ('rescued','lost','both_failed'))
        def cost(d):return sum(float(v['seconds']) for v in d.values())
        assert isclose(float(p['time_ratio']),cost(y)/cost(x))
    for row in rows('rounds.csv'):
        a,m,j=row['alpha'],row['method'],int(row['round'])
        entries=indexed[int(row['r']),a,m].values()
        assert int(row['active'])==sum(int(b['rounds'])>=j for b in entries)
    print('Verified all 10,300 measured outcomes, summary counts, paired comparisons and round populations.')
    extra=rows('replay.csv')
    assert len(extra)==800
    group=indexed[50,'all','Retry99.9']
    assert {(b['alpha'],int(b['index'])) for b in extra}==group.keys()
    for b in extra:
        ref=group[b['alpha'],int(b['index'])]
        assert [b['errors'],b['rounds'],b['iterations']]==[ref['errors'],ref['rounds'],ref['ldpc_iterations']]
        assert (b['parity'],b['errors'])==('1','0')
    print('Checked all 800 independent decoder replays against per-block records.')
    install()
    for r,a,i in [(50,95,0),(60,100,0),(70,105,0),(100,120,0)]:
        key=r,a,i
        d=json.loads(run.path(key,run.RAW if r==50 else depth_check.DATA).read_text())
        m={50:'Q99.9',100:'Q97'}.get(r,'Adaptive')
        code,_,x,w=sample(*key)
        cfg=adaptive_config(r,a)
        assert d['cuts'][m]==[cfg[2]['agp']]*2
        replay=family((code,cfg,x,w),'agp',damped_order=(True,))['D-AGP']
        assert [(u['errors'],u['iterations'],u['parity']) for u in replay]==[
            (u['errors'],u['it'],u['ok']) for u in d['paths'][m]]
        print(f'Family decoder matched {m} at r={r}, alpha={a/100:.2f}, index={i}, rounds={len(replay)}.')


if __name__=='__main__':verify()
