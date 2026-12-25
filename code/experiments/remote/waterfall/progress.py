from pathlib import Path
import json,collections
data=collections.defaultdict(list)
for f in Path('raw').glob('*.json'):
 r=json.loads(f.read_text())
 data[r['alpha']].append(r['runs'])
print('Completed',sum(map(len,data.values())))
for a,g in sorted(data.items()):
 print(a,len(g),[(m,sum(h[m][-1]['errors']>0 for h in g),round(sum(sum(z['seconds'] for z in h[m]) for h in g)/len(g),2)) for m in ('Full','Damped','AGP')])
