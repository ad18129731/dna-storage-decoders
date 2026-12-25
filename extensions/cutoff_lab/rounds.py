"""Exact cap sensitivity derived by truncating previously observed trajectories."""
from .analyze import *
def run_caps(phase):
    records=defaultdict(list)
    for file in sorted((ROOT/phase).glob('*.json')):
        r,a,i=map(int,file.stem.split('-'))
        obj=json.loads(file.read_text())
        for m,h in (obj if phase=='pilot' else obj['paths']).items():
            for g in ['all',stratum(r,a),str(r)]:records[g,m].append(h)
    rows=[]
    for (g,m),arr in sorted(records.items()):
        for cap in range(1,21):
            active=[h[cap-1] for h in arr if len(h)>=cap]
            last=[h[min(len(h),cap)-1] for h in arr]
            rows.append(dict(group=g,policy=m,cap=cap,n=len(arr),failed=sum(u['errors']>0 for u in last),
                undetected=sum(u['errors']>0 and u['ok'] for u in last),active=len(active),
                candidates_active=mean(u['candidates']/2048 for u in active) if active else None,
                missing_active=mean(u['excluded'] for u in active) if active else None,
                mean_errors=mean(u['errors'] for u in last),total_s=sum(t['seconds'] for h in arr for t in h[:cap])))
    table(phase+'_caps.csv',rows)
if __name__=='__main__':
    for phase in ['pilot','test','transfer']:run_caps(phase)
