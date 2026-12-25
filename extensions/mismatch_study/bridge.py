"""Diagnose asymmetry under an insertion/deletion swap, without LDPC or retries.

Run from the project root with python -m mismatch_study.bridge. Uses one process.
All four controls reuse the same simulated reads. The only screen, when used,
comes from the ordinary matched model and is held fixed for a given word.

For a fixed read length, swapping i and d multiplies each allowed path by the
same (i/d)**(length-128) if the stay factor is always 1-i-d. At the lower and
upper boundaries, the ordinary model instead replaces a forbidden move by
a stay. Let L,H be the number of stays at the lower,upper boundaries. The
log conditional prior ratio (beta=0.4 over beta=0.6) gains
    (L-H) log((1-i)/(1-d)) + log(Z_0.6 / Z_0.4),
where Z is the probability of the given length. Taking the conditional
expectation gives KL for each length. Each length is weighted by its probability
under true CH-1. All prior comparisons are for one read before observing bases.

In the 'discard' diagnostic, forbidden move mass is discarded on both sides.
The process is substochastic. Conditioning on reaching the endpoint yields
a valid prior on paths staying inside the shared interval. There is no change
to the simulator. In the 'prior_only' diagnostic the drift recursions use
the fixed symbol prior without messages from other reads. The final symbol
evidence still combines all reads. Both changes are diagnostic controls only.
"""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
import csv
import ctypes as ct
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
import study as s
import fast
from experiment import exact_weights

HERE = Path(__file__).resolve().parent
N, R, A, NW = 128, 100, 165, 24
SEED = 889173
BETAS = (.40, .60)
MODELS = ('full', 'frozen_q97')
BOUNDS = ('redirect', 'discard')
MESSAGES = ('coupled', 'prior_only')


def save(name, rows):
    with (HERE / ('bridge' + name + '.csv')).open('w', newline='') as f:
        c = csv.DictWriter(f, fieldnames=list(rows[0]))
        c.writeheader()
        c.writerows(rows)


def rates(true, b):
    t = true['p_ins'] + true['p_del']
    return dict(true, p_ins=t*b, p_del=t*(1-b))


def path_moments(cp, discard):
    """Return all powers and endpoint-weighted first moments of boundary stays."""
    states = np.arange(cp['Dmin'],cp['Dmax']+1)
    size = len(states)
    pi,pd = cp['p_ins'],cp['p_del']
    step = (1-pi-pd)*np.eye(size) + pi*np.eye(size,k=1) + pd*np.eye(size,k=-1)
    if not discard:
        step[0,0] += pd
        step[-1,-1] += pi
    powers = np.empty((N+1,size,size))
    powers[0] = np.eye(size)
    zero = -cp['Dmin']
    moments = np.zeros((2,size))
    for j in range(N):
        moments = moments @ step
        for idx,k in enumerate((0,size-1)):
            moments[idx,k] += powers[j,zero,k]*step[k,k]
        powers[j+1] = powers[j] @ step
    return states,powers,powers[N,zero],moments/powers[N,zero]


def prior_analysis():
    sums, rows = [], []
    for a in (90,130,150,165,180):
        true = s.channel_params(1,a/100,N)
        states,_,weights,_ = path_moments(true, False)
        np.testing.assert_allclose(weights.sum(),1,atol=1e-12,rtol=0)
        minus,plus = [rates(true,b) for b in BETAS]
        i,d = minus['p_ins'],minus['p_del']
        for boundary in BOUNDS:
            discard = boundary=='discard'
            _,p0,z0,(ll,hh) = path_moments(minus,discard)
            _,p1,z1,_ = path_moments(plus,discard)
            kl = np.log(z1/z0) + states*np.log(i/d)
            if not discard:
                kl += (ll-hh)*np.log((1-i)/(1-d))
            assert kl.min() > -1.e-11
            if discard:
                assert np.abs(kl).max() < 1.e-11
                kl = np.zeros_like(kl)
            tv_bound = np.minimum(1,np.sqrt(np.maximum(kl,0)/2))
            origin = []
            for j,tail in enumerate(states):
                length = int(N+tail)
                m0 = exact_weights(N,length,states,p0)
                m1 = exact_weights(N,length,states,p1)
                tv = .5*np.abs(m0-m1).sum(0).mean()
                assert tv <= tv_bound[j]+1.e-7
                if discard:
                    assert tv < 1e-12
                origin.append(tv)
                rows.append(dict(alpha=a/100,boundary=boundary,length=length,
                                 true_probability=weights[j],z40=z0[j],z60=z1[j],
                                 expected_low_stays40=ll[j],expected_high_stays40=hh[j],
                                 kl40_to_60=kl[j],path_tv_bound=tv_bound[j],origin_tv=tv))
            sums.append(dict(alpha=a/100,boundary=boundary,lo=states[0],hi=states[-1],
                             kl40_to_60=weights@kl,path_tv_bound=weights@tv_bound,
                             origin_tv=weights@origin))
    save('_lengths', rows)
    save('_prior', sums)


def diagnostic(directory):
    """Instrument a private copy of the ordinary APP kernel, kept only in /tmp."""
    source = (HERE.parent/'kernels.cpp').read_text().split('// Same 256-point')[0]
    replacements = [
        ('double pi,double pd,double *gamma){',
         'double pi,double pd,double *gamma,int discard,int prior_only){'),
        ('v(1-(t==2?0:pi)-(t==1?0:pd))*base[u]',
         'v(discard?1-pi-pd:1-(t==2?0:pi)-(t==1?0:pd))*base[u]'),
        ('combine(tab,x,L);', '''
        if(!prior_only) combine(tab,x,L);
        else {
            V avg=v(0.);
            for(int k=0;k<Q;k++) avg+=v(p[i*Q+k])*load4(T+k*4);
            for(int r=0;r<R;r++) L[r]=avg;
        }''')]
    for old,new in replacements:
        assert source.count(old)==1
        source = source.replace(old,new)
    lib = Path(directory)/'bridge.so'
    subprocess.run(['clang++','-std=c++17','-O3','-mcpu=native','-ffp-contract=off',
                    '-dynamiclib','-x','c++','-','-framework','Accelerate','-o',str(lib)],
                   input=source,text=True,check=True,env={**os.environ,'TMPDIR':directory})
    fn = ct.CDLL(str(lib)).app
    fn.argtypes = fast.lib.app.argtypes + [ct.c_int,ct.c_int]
    fn.restype = None
    return fn


def evidence(fn, obs, cp, prior, boundary, message):
    y,lens = obs
    sub = np.ascontiguousarray(cp['p_sub'],np.float64)
    assert prior.flags.c_contiguous and prior.dtype==np.float64
    assert y.shape==(R,160) and lens.shape==(R,)
    assert np.all((lens-N>=cp['Dmin']) & (lens-N<=cp['Dmax']))
    g = np.zeros_like(prior)
    fn(y.ctypes.data,lens.ctypes.data,s.W41.ctypes.data,prior.ctypes.data,
       sub.ctypes.data,cp['Dmin'],cp['Dmax'],cp['p_ins'],cp['p_del'],
       g.ctypes.data,int(boundary=='discard'),int(message=='prior_only'))
    diff = ''
    if boundary=='redirect' and message=='coupled':
        native = fast.app_calc(obs,s.W41,prior,cp['p_ins'],cp['p_del'],
                               cp['Dmin'],cp['Dmax'],sub,output_table=s.W41)
        diff = float(np.max(np.abs(g-native)))
        assert diff<1e-8
        np.testing.assert_array_equal(native.argmax(1),g.argmax(1))
    omitted = prior==0
    count = omitted.sum(1,keepdims=True)
    g = np.where(omitted,.01/np.maximum(1,count),g*np.where(count,.99,1.))
    assert np.all(np.isfinite(g)) and np.all(g>=0) and np.allclose(g.sum(1),1)
    return g,diff


def first_pass(fn):
    true,distance,cuts = s.setup(A/100,R)
    models = [rates(true,b) for b in BETAS]
    rows = []
    idx = np.arange(N)
    for j in range(NW):
        rng = np.random.default_rng([SEED,R,A,j])
        sent = rng.integers(256,size=N)
        reads = s.transmit(sent,R,true,rng)
        y,lens = fast.pack([reads])
        for model in MODELS:
            mask = s.keep(distance(reads),cuts['agp']) if model=='frozen_q97' else np.ones((N,256),bool)
            prior = np.ascontiguousarray(mask/mask.sum(1,keepdims=True),np.float64)
            for boundary in BOUNDS:
                for message in MESSAGES:
                    results = [evidence(fn,(y[0],lens[0]),cp,prior,boundary,message) for cp in models]
                    (left,err0),(right,err1) = results
                    nll = lambda g: -np.log(np.maximum(g[idx,sent],1e-12)).mean()
                    ser = lambda g: (g.argmax(1)!=sent).mean()
                    tv = .5*np.abs(left-right).sum(1).mean()
                    gap = np.max(np.abs(left-right))
                    if boundary=='discard' and message=='prior_only':
                        assert gap<1e-9
                    rows.append(dict(word=j,model=model,boundary=boundary,messages=message,
                                     nll40=nll(left),nll60=nll(right),delta_nll=nll(right)-nll(left),
                                     ser40=ser(left),ser60=ser(right),delta_ser=ser(right)-ser(left),
                                     evidence_tv=tv,max_abs_diff=gap,
                                     hard_disagreement=(left.argmax(1)!=right.argmax(1)).mean(),
                                     native_max_diff=max(err0,err1),mean_k=mask.sum(1).mean(),
                                     miss=(~mask[idx,sent]).mean()))
    save('_words',rows)
    summaries = []
    rng = np.random.default_rng([SEED,R,A,991])
    draws = rng.integers(NW,size=(10000,NW))
    for model in MODELS:
        for boundary in BOUNDS:
            for message in MESSAGES:
                group = [u for u in rows if (u['model'],u['boundary'],u['messages'])==(model,boundary,message)]
                assert [u['word'] for u in group]==list(range(NW))
                out = dict(reads=R,alpha=A/100,words=NW,model=model,boundary=boundary,messages=message)
                for key in ('nll40','nll60','delta_nll','ser40','ser60','delta_ser','evidence_tv',
                            'hard_disagreement','mean_k','miss'):
                    values = np.array([u[key] for u in group])
                    out[key] = values.mean()
                    if key in ('delta_nll','delta_ser','evidence_tv'):
                        out[key+'_lo95'],out[key+'_hi95'] = np.quantile(values[draws].mean(1),[.025,.975])
                out['max_abs_diff'] = max(u['max_abs_diff'] for u in group)
                out['native_max_diff'] = max(u['native_max_diff'] for u in group)
                summaries.append(out)
    save('_summary',summaries)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertion checks enabled.')
    prior_analysis()
    with TemporaryDirectory(prefix='app_bridge_',dir='/tmp') as tmp:
        first_pass(diagnostic(tmp))
