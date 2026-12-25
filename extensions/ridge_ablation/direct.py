"""Unregularized least-squares screening on exactly the paired ablation reads."""
from run import *
from pathlib import Path
from time import perf_counter
def direct_setup(a, penalty=0):
    cp=channel_params(1,a/100,N)
    weights=neighborhood(tables(cp),1.)
    recipes=W41@cp['p_sub'].T
    b=recipes.mean(0)
    var=recipes.var(0).mean()
    def score(w,diagnostic=False):
        g,B=statistics(w,weights,b)
        # Ordinary least squares, no regularization. Solve without explicitly
        # constructing the inverse. Fall back to least squares if singular.
        try: delta=np.linalg.solve(g+penalty*np.eye(N),B)
        except np.linalg.LinAlgError: delta=np.linalg.lstsq(g+penalty*np.eye(N),B,rcond=None)[0]
        x=recipes-b
        d=((delta**2).sum(1,keepdims=True)+(x*x).sum(1)-2*delta@x.T)/(2*var)
        d-=d.min(1,keepdims=True)
        d+=np.log(np.exp(-d).sum(1,keepdims=True))
        if diagnostic:return d,np.linalg.cond(g),np.abs(delta).max(),((b+delta)<0).mean()
        return d
    return cp,score

if __name__=='__main__':
    if sys.argv[1] in ('screen','ridge-simple'):
        penalty=4 if sys.argv[1]=='ridge-simple' else 0
        with (ROOT/('ridge_simple_screen.csv' if penalty else 'direct_screen.csv')).open('w') as f:
            out=csv.writer(f);out.writerow(['alpha','word','seconds','cutoff','kept','correct_kept','top1','top16','top64','rank_sum','condition','max_delta','negative_fraction'])
            for a in ALPHAS:
                cp,fun=direct_setup(a,penalty);cut=calibrate(a,cp,[fun])[0]
                for i in range(200):
                    rng=np.random.default_rng([441754,a,i])
                    x=rng.integers(256,size=N);w=transmit(x,100,cp,rng)
                    t=perf_counter();d=fun(w);elapsed=perf_counter()-t
                    _,cond,maxdelta,negative=fun(w,True)
                    mask=keep(d,cut);rank=(d<d[np.arange(N),x,None]).sum(1)+1
                    out.writerow([a,i,elapsed,cut,mask.sum(),mask[np.arange(N),x].sum(),(rank<=1).sum(),(rank<=16).sum(),(rank<=64).sum(),rank.sum(),cond,maxdelta,negative])
                f.flush();print(a,flush=True)
