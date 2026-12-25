"""Check full and reduced output invariants and trial independence."""
from study import setup,inner,quality,W41,N,GROUPS,transmit,np,Path,json
import pandas as pd
model = setup(1.,100)
rng = np.random.default_rng(78190)
x = rng.integers(256,size=N)
y = [transmit(x,100,model[0],rng)]
assert np.allclose(GROUPS[64],np.array([W41[i::64].mean(0) for i in range(64)]))
full = inner(y,model,'full')[0]
all_active = inner(y,(model[0],model[1],{'agp':np.inf}),'agp')[0]
np.testing.assert_allclose(full,all_active,atol=1e-11)
gamma,p,*_ = inner(y,model,'agp')
tail = (gamma*(p==0)).sum(1)
np.testing.assert_allclose(tail,.01*(p==0).any(1))
uniform = np.full((N,256),1/256)
assert abs(quality(x,uniform,uniform)[0]['rate_1.0'])<1e-10
assert abs(quality(x,np.eye(256)[x],uniform)[0]['rate_1.0']-8)<1e-8
df = pd.read_csv('results/trials.csv')
assert df.groupby('seed').method.nunique().sum()==len(df)
assert df.groupby('seed').unit.nunique().max()==1
for file in Path('data').glob('*/*/[0-9]*.json'):
    for row in json.loads(file.read_text()):
        if 'history' in row:
            assert row['failed']==int(row['final_errors']!=0)
            assert row['iterations']==sum(r['iterations'] for r in row['history'])
print('Checks passed for',len(df),'decoder records')
