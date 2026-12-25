"""Time inner decoding alone, with online preprocessing included."""
import study as s
import numpy as np
import csv
from itertools import permutations
with open('word_times.csv','w') as f:
    write = csv.writer(f)
    write.writerow(['r','unit','method','prep','app','seconds'])
    for r in [50,75,100,125,150]:
        model = s.setup(1.,r)
        rng = np.random.default_rng([719035,r])
        for i,order in enumerate([s.PRIMARY]+list(permutations(s.PRIMARY))):
            y = s.transmit(rng.integers(256,size=s.N),r,model[0],rng)
            for m in order:
                _,_,prep,app = s.inner([y],model,m)
                if i:
                    write.writerow([r,i,m,prep,app,prep+app])
        f.flush()
        print(r,flush=True)
