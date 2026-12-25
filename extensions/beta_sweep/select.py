"""Lock challengers for fresh validation using only the first eight blocks per setting."""
from collections import defaultdict
import json
import math
from .run import ROOT,CHOICE,keys,path,protocol,validate
from .models import SCREEN_N,BASE,BETAS,METHODS
from posterior_suite.run import save


def choose():
    assert json.loads((ROOT/'sweep_protocol.json').read_text())==protocol('sweep')
    by=defaultdict(list)
    for key in keys('sweep'):
        d=json.loads(path(key).read_text())
        validate(key,d)
        for result in d['results']:
            by[key[1],result['method'],result['beta']].append(result['rounds'])
    selected={}
    for r in (50,100):
        selected[str(r)]={}
        for m in METHODS:
            candidates={}
            for b in BETAS:
                records=by[r,m,b]
                assert len(records)==3*SCREEN_N
                failures=sum(h[-1]['errors']!=0 for h in records)
                elapsed=math.fsum(row['seconds'] for h in records for row in h)
                if b!=BASE:candidates[b]=(failures,elapsed)
                print(r,m,b,failures,round(elapsed,2))
            best=min(candidates,key=lambda b:candidates[b])
            fastest=min(candidates,key=lambda b:candidates[b][::-1])
            selected[str(r)][m]=dict(reliability=best,speed=fastest)
    if CHOICE.exists():
        assert selected==json.loads(CHOICE.read_text())
    else:
        assert not (ROOT/'confirm_protocol.json').exists()
        save(CHOICE,selected)
    print('Alternatives:',selected)
    return selected


if __name__=='__main__':choose()
