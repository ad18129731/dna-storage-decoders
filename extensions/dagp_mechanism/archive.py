"""Reanalyze existing matched study records without adding replicate inputs."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from math import comb

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent

def read(path):
    with (PROJECT/path).open() as f:
        return list(csv.DictReader(f))

def pairs(rows,key,methods):
    groups=defaultdict(dict)
    for row in rows:
        if row['method'] in methods:
            groups[tuple(row[k] for k in key)][row['method']]=row
    assert all(set(g)==set(methods) for g in groups.values())
    return [(g[methods[0]],g[methods[1]]) for g in groups.values()]

def write(name, rows):
    with (ROOT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def analyze(label,p,fl,fe,rd,it):
    a,b=zip(*p)
    fail_a=[int(x[fl])>0 for x in a];fail_b=[int(x[fl])>0 for x in b]
    one_a=[int(x[rd])==1 for x in a];one_b=[int(x[rd])==1 for x in b]
    res=[u and not v for u,v in zip(fail_a,fail_b)];lost=[v and not u for u,v in zip(fail_a,fail_b)]
    n=sum(res)+sum(lost)
    pval=min(1.,2*sum(comb(n,i) for i in range(min(sum(res),sum(lost))+1))/2**n)
    both_retry=[(x,y) for x,y in p if int(x[rd])>1 and int(y[rd])>1]
    out=dict(group=label,n=len(p),dapp_fail=sum(fail_a),dagp_fail=sum(fail_b),rescued=sum(res),lost=sum(lost),mcnemar_p=pval,
             dapp_time=sum(float(x['seconds']) for x in a),dagp_time=sum(float(x['seconds']) for x in b),
             dapp_rounds=mean(int(x[rd]) for x in a),dagp_rounds=mean(int(x[rd]) for x in b),
             dapp_iters=mean(int(x[it]) for x in a),dagp_iters=mean(int(x[it]) for x in b),
             dapp_first_error=mean(int(x[fe]) for x in a),dagp_first_error=mean(int(x[fe]) for x in b),
             dapp_first_pass=sum(one_a),dagp_first_pass=sum(one_b),
             dapp_first_only=sum(u and not v for u,v in zip(one_a,one_b)),dagp_first_only=sum(v and not u for u,v in zip(one_a,one_b)),
             both_retry=len(both_retry),
             dapp_rounds_both_retry=mean(int(x[rd]) for x,y in both_retry) if both_retry else '',
             dagp_rounds_both_retry=mean(int(y[rd]) for x,y in both_retry) if both_retry else '')
    return out

def main():
    local=read('fig14_all/blocks.csv')
    post=pairs(local,('r','alpha','index'),('D-APP','D-AGP'))
    assert len(post)==5900
    remote=read('dna-storage-decoders/results/tables/remote/waterfall/results/blocks.csv')
    rounds=read('dna-storage-decoders/results/tables/remote/waterfall/results/rounds.csv')
    first={(r['alpha'],r['block'],r['method']):r['errors'] for r in rounds if r['attempt']=='1'}
    for row in remote:
        row['first_symbol_errors']=first[(row['alpha'],row['block'],row['method'])]
    ex=pairs(remote,('alpha','block'),('Damped','AGP'))
    assert len(ex)==1400
    waterfall=pairs(read('posterior_waterfall/blocks.csv'),('a100','index'),('D-APP','D-AGP'))
    assert len(waterfall)==700
    out=[]
    for r in [50,60,70,80,90,100]:
        subset=[p for p in post if int(p[0]['r'])==r and int(p[0]['published_grid'])]
        out.append(analyze(f'posterior grid {r}',subset,'errors','first_errors','rounds','iterations'))
    out.append(analyze('posterior waterfall',waterfall,'errors','first_errors','rounds','iterations'))
    for a in sorted({int(x['a100']) for x,y in waterfall}):
        out.append(analyze(f'posterior {a/100:.2f}',[p for p in waterfall if int(p[0]['a100'])==a],'errors','first_errors','rounds','iterations'))
    out.append(analyze('extrinsic waterfall',ex,'failed','first_symbol_errors','rounds','it'))
    for a in sorted({float(x['alpha']) for x,y in ex}):
        out.append(analyze(f'extrinsic {a:.2f}',[p for p in ex if float(p[0]['alpha'])==a],'failed','first_symbol_errors','rounds','it'))
    write('archive_summary.csv',out)
    # Remote rounds: compare only blocks active in both arms at each attempt.
    by=defaultdict(dict)
    for r in rounds:
        if r['method'] in ('Damped','AGP'):
            by[(float(r['alpha']),int(r['block']),int(r['attempt']))][r['method']]=r
    out=[]
    for a in sorted({k[0] for k in by}):
        for rd in [1,2,3,4,5,10,20]:
            p=[(v['Damped'],v['AGP']) for k,v in by.items() if k[0]==a and k[2]==rd and len(v)==2]
            if not p: continue
            out.append(dict(alpha=a,round=rd,n=len(p),dapp_errors=mean(int(x['errors']) for x,y in p),dagp_errors=mean(int(y['errors']) for x,y in p),dagp_candidates=mean(float(y['candidates']) for x,y in p),dapp_parity=sum(x['parity']=='True' for x,y in p),dagp_parity=sum(y['parity']=='True' for x,y in p)))
    write('archive_rounds.csv',out)
    # Stage timing by read depth (shallow main data).
    stages=read('paper/ieee/data/stages.csv')
    out=[]
    for r in sorted({int(x['r']) for x in stages}):
        for m in ('D-APP','D-AGP'):
            subset=[x for x in stages if int(x['r'])==r and x['method']==m]
            out.append(dict(reads=r,method=m,n=len(subset),**{f:sum(float(x[f]) for x in subset) for f in ('first_s','retry_s','prep_s','app_s','ldpc_s','feedback_s')}))
    write('archive_stages.csv',out)

if __name__=='__main__': main()
