"""Separate sensitivity test on LDPC matrix 1 at 2 other read depths with off-grid noise."""
from .analyze import *
from .calibrate import train
ALT=[(60,83),(60,98),(60,108),(90,98),(90,113),(90,123)]
ALT_START=53000
ALT_N=12
@lru_cache(None)
def plan(r,a):
    # Apply the same formula on newly calibrated channel words and seed-zero training blocks.
    f=json.loads((ROOT/f'cal/{r}-{a}.json').read_text())
    c=f['cuts']
    score={str(q):mean(t['bits'] for t in f['rows'] if t['q']==str(q)) for q in QS}
    rel=next(q for q in score if score[q]>=max(score.values())-.10)
    lookup={'Relative':rel,'Tight':'95','Aggressive':'90'}
    assert frozen()['choices']==dict(easy='Relative',edge='Tight',stress='Aggressive')
    q=lookup[frozen()['choices'][stratum(r,a)]]
    x=a/100+.005*(100-r)
    return q,{'TwoStage':(c['97'],c['99.9'],0),'Curve':(FIX,max(FIX,12.15545736+27.47039389*(x-1.20)),0),
              'Aggressive':(c['90'],c['99.9'],0),'ByScale':(c[q],c['99.9'],0)}
def transfer_arms(r,a):
    return plan(r,a)[1]
def external(k):
    r,a,i=k
    cfg=config(r,a)
    rng=np.random.default_rng([912843,a,i,r])
    code=code_for(1)
    sent=s.ldpc_encode(code,rng.integers(256,size=1280))
    assert s.ldpc_check(code,sent)
    w=[s.transmit(x,r,cfg[0],rng) for x in sent.reshape(16,128)]
    opts=transfer_arms(r,a)
    data,order,cpu=independent((code,cfg,sent,w),opts,i-ALT_START+ALT.index((r,a)))
    validate(data,opts)
    dump(path(k,'transfer'),dict(order=order,paths=data,cpu=cpu))
if __name__=='__main__':
    assert __debug__
    (ROOT/'transfer').mkdir(exist_ok=True)
    needed=[k for k in ALT if not (ROOT/('cal/%d-%d.json'%k)).exists()]
    if needed:pool(train,needed)
    table('transfer_schedules.csv',[dict(r=r,alpha=a/100,band=stratum(r,a),policy=m,by_scale_first_q=plan(r,a)[0],first_tau=t,retry_tau=b) for r,a in ALT for m,(t,b,inc) in transfer_arms(r,a).items()])
    keys=jobs(ALT_N,ALT_START,ALT)
    todo=[k for k in keys if not path(k,'transfer').exists()]
    if todo:pool(external,todo)
    analyze('transfer',keys,transfer_arms)
