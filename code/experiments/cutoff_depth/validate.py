"""Fresh independent timing and matched BLER for the previously frozen cutoffs."""
from functools import lru_cache
import hashlib, math
import json
from . import screen as sc
from .select import select

ROOT=sc.ROOT
DATA=ROOT/'validation'
START=100
PER_SCALE=20
HARD_N=100
LABELS=('D-APP','Q97','Retry99.9','Q99.9','Adaptive','Selected')


@lru_cache(None)
def frozen():
    return json.loads((ROOT/'frozen.json').read_text())


@lru_cache(None)
def arms(r):
    lookup={sc.name(p):p for p in sc.pairs(r)}
    adaptive=round(sc.percentile(r)*1000,1)
    return dict(zip(LABELS,(None,sc.DEFAULT,sc.RETRY,sc.LOOSE,(adaptive,adaptive),
                             lookup[frozen()['winners'][str(r)]])))


def keyname(p):
    return 'D-APP' if p is None else sc.name(p)


def jobs():
    # Interleave all depths, ordinary scales and the additional upper endpoint samples.
    rng=sc.np.random.default_rng(47115)
    result=[]
    assert HARD_N==5*PER_SCALE
    for j in range(PER_SCALE):
        subset=[(r,a,START+j) for r,a in sc.GRID]
        subset.extend((r,sc.PAPER[r][-1],START+PER_SCALE+4*j+u) for r in sc.DEPTHS for u in range(4))
        rng.shuffle(subset)
        result+=subset
    return result


def order(key):
    r,a,i=key
    distinct=list(dict.fromkeys(arms(r).values()))
    n=len(distinct)
    offsets=[0]+[((j+1)//2)*(1 if j%2 else -1) for j in range(1,n)]
    if n%2 and ((i-START)//n)%2:offsets.reverse()
    shift=i-START+sc.PAPER[r].index(a)
    return [distinct[(shift+j)%n] for j in offsets]


def protocol():
    assert select()[1]==frozen()
    sig=sc.protocol()
    for filename in ('select.py','validate.py','frozen.json'):
        sig['inputs']['cutoff_depth/'+filename]=hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()
    sig.update(timing='fresh independent timing for each distinct pair, cycled order',
               per_scale=PER_SCALE,largest_alpha=HARD_N,
               indices='100..119 on each scale and 120..199 on the largest scale of each depth',
               selection=frozen(),methods={str(r):{k:keyname(p) for k,p in arms(r).items()} for r in sc.DEPTHS})
    return sig


def job(key):
    r,a,i=key
    inp=sc.sample(r,a,i)
    cuts=sc.cutoffs(r,a)
    opts={keyname(p):[None,None] if p is None else [cuts[q] for q in p] for p in order(key)}
    paths={label:sc.base.decode(inp,cut) for label,cut in opts.items()}
    return dict(key=list(key),cuts=opts,paths=paths)


def check(key,data):
    assert list(key)==data['key']
    policies=order(key)
    assert list(data['paths'])==list(data['cuts'])==[keyname(p) for p in policies]
    assert len(data['paths'])==len(set(policies))
    first={}
    metrics=('errors','it','ok','candidates','excluded','single','nll','inner_errors','both')
    for p in policies:
        h=data['paths'][keyname(p)]
        sc.base.check_path(h)
        assert all(math.isfinite(v) for u in h for v in u.values())
        if p is None:
            assert h[0]['candidates']==256*2048 and not h[0]['excluded']
        else:
            stats=tuple(h[0][k] for k in metrics)
            assert first.setdefault(p[0],stats)==stats


if __name__=='__main__':
    sc.batch(DATA,jobs(),protocol(),job,check)
