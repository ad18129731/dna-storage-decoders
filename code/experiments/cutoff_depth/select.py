"""Freeze the depth-specific policy before touching the new samples."""
import csv
import json
import hashlib
from .screen import ROOT,RAW,keys,validate,protocol,DEPTHS,N,PAPER,name,path,pairs,save


def write(filename,rows):
    dst=ROOT/filename
    temp=dst.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(dst)


def select():
    if not __debug__:raise RuntimeError('Verification required')
    assert protocol()==json.loads((RAW/'protocol.json').read_text())
    assert set(RAW.glob('*-*-*.json'))=={path(RAW,k) for k in keys()}
    digest=hashlib.sha256()
    by_depth={r:[] for r in DEPTHS}
    for k in keys():
        raw=path(RAW,k).read_bytes()
        digest.update(raw)
        d=json.loads(raw)
        validate(k,d)
        by_depth[k[0]].append(d)
    scores=[]
    winners={}
    for r,records in by_depth.items():
        table=[]
        for p in pairs(r):
            normal=[d['paths'][name(p)] for d in records if not d['extra']]
            extra=[d['paths'][name(p)] for d in records if d['extra']]
            assert len(normal)==N*len(PAPER[r])
            fail=lambda group:sum(h[-1][1]>0 for h in group)
            table.append(dict(r=r,policy=name(p),first_q=p[0]/10,retry_q=p[1]/10,
                             regular_n=len(normal),regular_failed=fail(normal),
                             extra_n=len(extra),extra_failed=fail(extra),
                             failed_in_selection=fail(normal+extra),
                             regular_seconds=sum(u[0] for h in normal for u in h),
                             regular_rounds=sum(map(len,normal)),
                             regular_iterations=sum(u[3] for h in normal for u in h)))
        table.sort(key=lambda v:(v['failed_in_selection'],v['regular_seconds'],v['policy']))
        winners[str(r)]=table[0]['policy']
        for j,row in enumerate(table):
            row['rank']=j+1
            scores.append(row)
    return scores,{'search_digest':digest.hexdigest(),'rule':protocol()['selection'],'winners':winners}


def main():
    rows,result=select()
    f=ROOT/'frozen.json'
    if f.exists():
        assert json.loads(f.read_text())==result,'Selection changed'
    else:
        assert not (ROOT/'validation'/'protocol.json').exists()
        save(f,result)
    write('screen.csv',rows)
    print(result['winners'],flush=True)


if __name__=='__main__':main()
