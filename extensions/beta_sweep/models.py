"""Offline configuration and calibration. Only the receiver's indel split varies."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import study as s

ROOT=Path(__file__).resolve().parent
CELLS=((50,90),(100,130),(50,95),(100,150),(50,105),(100,165))
BETAS=('matched','0.35','0.40','0.45','0.50','0.55','0.60','0.70')
METHODS=('D-AGP','D-APP')
BASE='0.50'
SCREEN_N=8
CONFIRM_N=12
START={'sweep':2000,'confirm':2100}
WORKERS=4


def value(b):
    return 17/57 if b=='matched' else float(b)


def channel(a,b):
    true=s.channel_params(1,a/100,128)
    cp=dict(true)
    total=cp['p_ins']+cp['p_del']
    if b!='matched':
        cp['p_ins']=total*value(b)
        cp['p_del']=total*(1.-value(b))
    assert abs(cp['p_ins']+cp['p_del']-total)<1e-15
    assert abs(cp['p_ins']/total-value(b))<1e-14 and cp['Dmax']-cp['Dmin']<=29
    return cp


def make_score(cp):
    weights=s.neighborhood(s.tables(cp),1.)
    recipes=s.W41@cp['p_sub'].T
    def distance(y):
        return s.scores(s.statistics(y,weights,recipes.mean(0)),recipes,4.,'density')
    return distance


def calibrate(key):
    r,a,b=key
    cp=channel(a,b)
    score=make_score(cp)
    rng=np.random.default_rng([70311,r,a])
    d=[]
    for i in range(48):
        x=rng.integers(256,size=128)
        data=s.transmit(x,r,cp,rng)
        d.append(score(data)[np.arange(128),x])
    return dict(r=r,a=a,label=b,beta=value(b),q97=float(np.quantile(d,.97)),
                pi=cp['p_ins'],pd=cp['p_del'],ps=cp['p_s'],lo=cp['Dmin'],hi=cp['Dmax'])


@lru_cache(None)
def cuts():
    rows=json.loads((ROOT/'calibration.json').read_text())
    return {(u['r'],u['a'],u['label']):u['q97'] for u in rows}


@lru_cache(None)
def receiver(r,a,b):
    cp=channel(a,b)
    return cp,make_score(cp),dict(agp=cuts()[r,a,b])
