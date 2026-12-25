"""Test first-pass drift-state estimation against known simulator paths."""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import ctypes as ct
import csv
from pathlib import Path
import subprocess
from functools import lru_cache
import numpy as np
import study as s
import fast
from composite_alphabet import composite_encode
from fig14_all.depth import kernel
from tune import keep

ROOT=Path(__file__).resolve().parent
CONDITIONS=((50,95),(100,95),(100,120),(100,130))
NWORDS=200


def build():
    source=(ROOT.parent/'kernels.cpp').read_text().split('// Same 256-point')[0]
    signature='double pi,double pd,double *gamma){'
    target='for(int d=1;d<=nd;d++)dest[d]=b[d]*inv;'
    assert source.count(signature)==source.count(target)==1
    source=source.replace(signature,'double pi,double pd,double *gamma,double *drift){')
    capture='''
            if(pass && i>0){
                double total_joint=0.;
                for(int d=1;d<=nd;d++)total_joint+=f[i][r][d]*dest[d];
                double *out=drift+(r*(N-1)+i-1)*nd;
                for(int d=1;d<=nd;d++)out[d-1]=total_joint>0 ? f[i][r][d]*dest[d]/total_joint : 1./nd;
            }
'''
    source=source.replace(target,target+capture)
    for depth in (50,100):
        text=source.replace('constexpr int R=100,',f'constexpr int R={depth},')
        subprocess.run(['clang++','-std=c++17','-O3','-mcpu=native','-ffp-contract=off','-dynamiclib','-x','c++','-','-framework','Accelerate','-o',str(ROOT/f'drift{depth}.so')],input=text,text=True,check=True)


def transmit_with_path(symbols,depth,cp,rng):
    x=composite_encode(s.W41,symbols,depth,rng)
    drift=np.zeros(depth,dtype=int)
    path=np.empty_like(x)
    for i in range(len(symbols)):
        u=rng.random(depth)
        delete=(u<cp['p_del']) & (drift>cp['Dmin'])
        duplicate=(u>=cp['p_del']) & (u<cp['p_del']+cp['p_ins']) & (drift<cp['Dmax'])
        drift+=duplicate.astype(int)-delete
        path[:,i]=drift
    copies=1+np.diff(path,prepend=0,axis=1)
    letters=np.repeat(x.ravel(),copies.ravel())
    cdf=cp['p_sub'].T.cumsum(axis=1)
    observed=(rng.random((len(letters),1))>=cdf[letters,:-1]).sum(axis=1)
    return np.split(observed,copies.sum(axis=1).cumsum()[:-1]),path


@lru_cache(None)
def diagnostic(depth):
    dll=ct.CDLL(str(ROOT/f'drift{depth}.so'))
    fn=dll.app
    fn.argtypes=fast.lib.app.argtypes+[ct.c_void_p]
    fn.restype=None
    return fn


def word(reads,truth,symbols,cfg,mode):
    cp,distance,cuts=cfg
    r=len(reads)
    p=np.full((128,256),1/256)
    if mode=='Screened':
        mask=keep(distance(reads),cuts['agp'])
        p*=mask;p/=p.sum(1,keepdims=True)
    else:mask=np.ones_like(p,dtype=bool)
    y=np.zeros((r,160),np.int32)
    lengths=np.array([len(x) for x in reads],np.int32)
    for i,x in enumerate(reads):y[i,:len(x)]=x
    sub=np.ascontiguousarray(cp['p_sub'],np.float64)
    lo,hi=cp['Dmin'],cp['Dmax'];nd=hi-lo+1
    g=np.zeros_like(p);drift=np.zeros((r,127,nd))
    args=(y.ctypes.data,lengths.ctypes.data,s.W41.ctypes.data,p.ctypes.data,sub.ctypes.data,lo,hi,cp['p_ins'],cp['p_del'])
    diagnostic(r)(*args,g.ctypes.data,drift.ctypes.data)
    assert np.allclose(drift.sum(2),1) and np.allclose(g.sum(1),1)
    # Instrumentation must preserve ordinary APP output.
    expected=np.zeros_like(g);kernel(r)(*args,expected.ctypes.data)
    assert np.allclose(g,expected,rtol=0,atol=1e-14)
    actual=truth[:,:-1]
    truth_prob=np.take_along_axis(drift,(actual-lo)[:,:,None],axis=2)[:,:,0]
    post_mean=drift@np.arange(lo,hi+1,dtype=float)
    map_state=drift.argmax(2)+lo
    return dict(mode=mode,mean_candidates=float(mask.sum(1).mean()),excluded=int((~mask[np.arange(128),symbols]).sum()),
                drift_map_accuracy=float((map_state==actual).mean()),drift_mean_abs_error=float(abs(post_mean-actual).mean()),
                drift_map_abs_error=float(abs(map_state-actual).mean()),drift_true_nll=float(-np.log(np.maximum(truth_prob,1e-12)).mean()),
                drift_true_prob=float(truth_prob.mean()))


def main():
    build()
    rows=[]
    for depth,a in CONDITIONS:
        cfg=s.setup(a/100,depth)
        for i in range(NWORDS):
            rng=np.random.default_rng([938270,depth,a,i]);symbols=rng.integers(256,size=128)
            state=rng.bit_generator.state
            reads,truth=transmit_with_path(symbols,depth,cfg[0],rng)
            # Exact channel equivalence check on each word.
            rng.bit_generator.state=state
            original=s.transmit(symbols,depth,cfg[0],rng)
            assert all(np.array_equal(x,y) for x,y in zip(reads,original))
            for mode in ('Full','Screened'):
                rows.append(dict(reads=depth,alpha100=a,index=i,**word(reads,truth,symbols,cfg,mode)))
        print(f'{depth} reads alpha {a/100}: {NWORDS} matched words',flush=True)
    with (ROOT/'drift_words.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    rng=np.random.default_rng(24958);summary=[]
    for depth,a in CONDITIONS:
        pairs={m:[x for x in rows if x['reads']==depth and x['alpha100']==a and x['mode']==m] for m in ('Full','Screened')}
        assert [x['index'] for x in pairs['Full']]==[x['index'] for x in pairs['Screened']]
        boot=rng.integers(0,NWORDS,size=(10000,NWORDS))
        for metric in ('drift_map_accuracy','drift_mean_abs_error','drift_map_abs_error','drift_true_nll','drift_true_prob'):
            full=np.array([x[metric] for x in pairs['Full']]);screened=np.array([x[metric] for x in pairs['Screened']]);diff=screened-full
            lo,hi=np.quantile(diff[boot].mean(1),[.025,.975])
            summary.append(dict(reads=depth,alpha100=a,words=NWORDS,metric=metric,full=full.mean(),screened=screened.mean(),difference=diff.mean(),lo95=lo,hi95=hi))
    with (ROOT/'drift_summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    print('Verified simulation path and APP output for all 1,600 word runs.',flush=True)

if __name__=='__main__':main()
