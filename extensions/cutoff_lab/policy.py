"""Use the exact frozen cutoffs without needing simulation truth or a known payload."""
from pathlib import Path
from functools import lru_cache
import json,math

@lru_cache(None)
def registry():
    return json.loads(Path(__file__).with_name('frozen.json').read_text())

def cutoff(reads,alpha,round_number,policy):
    """One-based outer round. Returns negative log threshold in nats, not probability."""
    if not isinstance(round_number,int) or not 1<=round_number<=20:raise ValueError('round_number must be 1..20')
    a=round(alpha*100)
    if not math.isclose(a/100,alpha,abs_tol=1.e-10):raise ValueError('Untested alpha')
    try:first,retry,step=registry()['grid'][f'{reads}-{a}'][policy]
    except KeyError as e:raise ValueError('Unconfirmed setting or policy. See schedules.csv.') from e
    return first if round_number==1 else min(20.,retry+step*(round_number-2)) if step else retry

def decode(code,words,alpha,policy):
    """For the existing project. Call fig14_all.depth.install() inside an isolated worker first."""
    from fig14_all.depth import fast,config,pack
    from posterior_suite.run import update
    if fast.pack is not pack:raise RuntimeError('Call fig14_all.depth.install() once in this worker')
    if len(words)!=16 or any(len(x)!=len(words[0]) for x in words):raise ValueError('Expected 16 equal-depth words')
    r=len(words[0])
    cutoff(r,alpha,1,policy)
    cp,dist,_=config(r,round(alpha*100))
    cache={};prior=None;iterations=[]
    for rd in range(1,21):
        tau=cutoff(r,alpha,rd,policy)
        gamma,_,_,_=fast.inner(words,(cp,dist,{'agp':tau}),'agp',prior,cache)
        y,ok,it,ext=fast.decode(code,gamma,20)
        iterations.append(it)
        if ok or rd==20:break
        prior=update(gamma,ext,prior,True)
    return y,ok,iterations
