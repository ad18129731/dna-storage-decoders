"""Verify that sparse output matches the retained part of dense GD-64."""
import numpy as np
import pandas as pd
from run import GD64, W41, app_calc, adaptive, tables, transmit, channel_params, N, neighborhood
rng = np.random.default_rng(87932)
for p in pd.read_csv('chosen.csv').itertuples():
    if p.alpha > 1:
        continue
    cp = channel_params(1,p.alpha,N)
    y = transmit(rng.integers(256,size=N),100,cp,rng)
    prior = adaptive(y,(neighborhood(tables(cp),p.power),p),W41@cp['p_sub'].T)
    args = (y,GD64,np.full((N,64),1/64),cp['p_ins'],cp['p_del'],cp['Dmin'],cp['Dmax'],cp['p_sub'])
    dense = app_calc(*args,output_table=W41)
    sparse = app_calc(*args,output_table=W41,output_mask=prior)
    expected = dense*(prior>0)
    expected /= expected.sum(1,keepdims=True)
    np.testing.assert_allclose(sparse,expected,atol=1e-11)
    assert (sparse[prior==0]==0).all()
    print(p.alpha, 'sparse output verified')
