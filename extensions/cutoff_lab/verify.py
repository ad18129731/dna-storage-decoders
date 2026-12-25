"""Check frozen inputs and decisions, then replay the deployment adapter."""
from .analyze import *
from .policy import decode, cutoff

def main():
    install()
    assert len(list((ROOT/'test').glob('*.json')))==N*len(GRID)
    for f,h in frozen()['env']['inputs'].items():assert digest(ROOT.parent/f)==h,f
    for f,h in frozen()['pilot_hashes'].items():assert digest(ROOT/'pilot'/f)==h,f
    for r,a in GRID:
        for m,(t,b,inc) in arms(r,a).items():
            for j in range(1,21):
                assert cutoff(r,a/100,j,m)==(t if j==1 else min(20.,b+inc*(j-2)) if inc else b)
    checks=[]
    for i,(r,a) in enumerate(GRID):
        key=(r,a,TEST_START)
        ref=json.loads(path(key,'test').read_text())['paths']
        code,_,x,w=sample(*key)
        m=list(arms(r,a))[i%4]
        y,ok,its=decode(code,w,a/100,m)
        h=ref[m]
        assert its==[u['it'] for u in h] and ok==h[-1]['ok'] and int((y!=x).sum())==h[-1]['errors']
        checks.append(dict(r=r,alpha=a/100,policy=m,rounds=len(its),iterations=sum(its),errors=int((y!=x).sum()),match=True))
    table('replay.csv',checks)
    print('Verified input hashes, 960 thresholds and',len(checks),'independent decoder replays')
if __name__=='__main__':main()
