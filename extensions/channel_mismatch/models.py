"""Only the receiver's model changes. The physical observations stay fixed."""
from functools import lru_cache
import numpy as np
import study as s
from fig14_all.depth import config

CELLS = ((50,90),(100,130))
PROFILES = ('matched','low20','high20','equal_indels','symmetric_sub')
METHODS = ('D-AGP','D-APP')


def channel(a, profile):
    assert profile in PROFILES
    true = s.channel_params(1, a/100, 128)
    factor = {'low20':.8, 'high20':1.2}.get(profile, 1.)
    cp = s.channel_params(1, (a/100)*factor, 128)
    # Hold the allowed drift interval fixed to avoid censoring any read length.
    cp['Dmin'],cp['Dmax'] = true['Dmin'],true['Dmax']
    if profile == 'equal_indels':
        cp['p_ins'] = cp['p_del'] = (true['p_ins']+true['p_del'])/2
    elif profile == 'symmetric_sub':
        p = true['p_s']
        cp['p_sub'] = (1-p)*np.eye(4)+(p/3)*(1-np.eye(4))
    np.testing.assert_allclose(cp['p_sub'].sum(0),1,atol=1e-14,rtol=0)
    np.testing.assert_allclose(cp['p_sub'].diagonal(),1-cp['p_s'],atol=1e-14,rtol=0)
    assert np.isclose(cp['p_ins']+cp['p_del']+cp['p_s'],factor*a/1000)
    return cp


@lru_cache(None)
def receiver(r, a, profile):
    cp = channel(a,profile)
    # Same length-conditioned bridge, ridge penalty and variance correction
    # as the original AGP score, all rebuilt under the assumed channel.
    weights = s.neighborhood(s.tables(cp),1.)
    recipes = s.W41 @ cp['p_sub'].T
    def distance(y):
        return s.scores(s.statistics(y,weights,recipes.mean(0)),recipes,4.,'density')

    # Standard cutoff procedure: independent words simulated under the
    # assumed channel only. No evaluation observations are used here.
    rng = np.random.default_rng([70311,r,a])
    costs = []
    for _ in range(48):
        x = rng.integers(256,size=128)
        z = s.transmit(x,r,cp,rng)
        costs.extend(distance(z)[np.arange(128),x])
    cut = float(np.quantile(costs,.97))
    if profile=='matched':
        assert cut == config(r,a)[2]['agp']
    return cp,distance,{'agp':cut}


def metadata(r,a,profile):
    cp,_,cuts=receiver(r,a,profile)
    return dict(reads=r,alpha=a/100,profile=profile,q97=cuts['agp'],
                **{k:(v.tolist() if k=='p_sub' else v) for k,v in cp.items()})
