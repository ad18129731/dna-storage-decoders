import numpy as np
import pandas as pd
from experiment import N,W41,tables,channel_params,transmit
from pilot import shortlist

ALPHAS = [.8,1.,1.2]
def neighborhood(lookup,power):
    # Flatten or sharpen the conditional origin distribution of each observed base.
    result = {}
    for length,(_,_,weights) in lookup.items():
        w = weights**power
        result[length] = w/w.sum(0)
    return result

def statistics(reads,weights,b):
    hist = {}
    for y in reads:
        if len(y) not in hist:
            hist[len(y)] = np.zeros((len(y),4))
        hist[len(y)][np.arange(len(y)),y] += 1
    gram = np.zeros((N,N))
    rhs = np.zeros((N,4))
    for length,c in hist.items():
        w = weights[length]
        depth = c[0].sum()
        gram += depth*(w@w.T)
        rhs += w@(c-depth*b)
    return gram,rhs

def scores(stats,recipes,ridge,kind):
    g,rhs = stats
    inv = np.linalg.inv(g+ridge*np.eye(N))
    delta = inv@rhs
    b = recipes.mean(0)
    if kind=='radius':
        p = np.maximum(b+delta,0)
        p /= p.sum(1,keepdims=True)
        return (p*p).sum(1,keepdims=True)+(recipes**2).sum(1)-2*p@recipes.T
    # Local response to the true recipe is h = diag(inv @ g).
    # Approximate residual variance with a Gaussian ridge model.
    h = (1-ridge*inv.diagonal())[:,None]
    variance = recipes.var(0).mean()*h*(1-h)
    x = recipes-b
    d = ((delta**2).sum(1,keepdims=True) + h*h*(x*x).sum(1)-2*h*(delta@x.T))/(2*variance)
    if kind=='scaled':
        return d
    # Negative log normalized weight. The equivalent radius depends on local density.
    d -= d.min(1,keepdims=True)
    return d + np.log(np.exp(-d).sum(1,keepdims=True))

def keep(d,threshold):
    return d<=np.maximum(threshold,d.min(1,keepdims=True))

def screen(alpha):
    cp = channel_params(1,alpha,N)
    recipes = W41@cp['p_sub'].T
    lookup = tables(cp)
    rng = np.random.default_rng(345000+int(10*alpha))
    sent = rng.integers(256,size=(72,N))
    reads = [transmit(x,100,cp,rng) for x in sent]
    truth = sent.ravel()
    split = 48*N
    rows = []
    for power in [.65,.85,1.,1.2,1.5]:
        weights = neighborhood(lookup,power)
        stats = [statistics(y,weights,recipes.mean(0)) for y in reads]
        for ridge in [1.,2.,4.,8.]:
            for kind in ['radius','scaled','density']:
                d = np.vstack([scores(s,recipes,ridge,kind) for s in stats])
                true = d[np.arange(len(d)),truth]
                threshold = np.quantile(true[:split],.97)
                mask = keep(d,threshold)
                # Also compare exclusion at a common expected budget.
                cut = np.quantile(d[:split],96/256)
                equal = keep(d[split:],cut)
                rows.append(dict(alpha=alpha,power=power,ridge=ridge,kind=kind,
                    threshold=threshold,train_k=mask[:split].sum(1).mean(),
                    valid_k=mask[split:].sum(1).mean(),miss_pct=100*(true[split:]>threshold).mean(),
                    matched_k=equal.sum(1).mean(),miss96_pct=100*(true[split:]>cut).mean()))
    return pd.DataFrame(rows)

if __name__=='__main__':
    grid = pd.concat([screen(a) for a in ALPHAS],ignore_index=True)
    grid.to_csv('grid.csv',index=False)
    best = grid.loc[grid.groupby(['alpha','kind']).train_k.idxmin()]
    print(best.round(4).to_string(index=False))
    best.loc[best.groupby('alpha').train_k.idxmin()].to_csv('chosen.csv',index=False)
