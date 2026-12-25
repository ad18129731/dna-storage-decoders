"""Compare 20 x 20 feedback against up to 400 uninterrupted LDPC iterations."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from agp_to_ldpc.checks import trial
from .run import first, COUNT, ITERS, ROUNDS, WORKERS, LOW, reference, path, validate
from .analyze import write


def control():
    # Repeat both nontrivial 100-read transition points of the original
    # ridge pilot. The earlier pilot also ran 400 iterations on eight
    # blocks from the four main settings. Keep those outcomes separate.
    # Also check all 24 blocks at any other lower setting with at least
    # one recovery. These extra controls are exploratory.
    cells={(100,17),(100,18)}
    for r,a in LOW:
        for i in range(COUNT):
            h=json.loads(path((r,a,i)).read_text())['methods']['Ridge']
            if h[0]['errors'] and not h[-1]['errors']:
                cells.add((r,a))
    keys=[(r,a,i,ITERS*ROUNDS) for r,a in sorted(cells) for i in range(COUNT)]
    print('Continuous control cells',sorted(cells),flush=True)
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn')) as pool:
        entries=list(pool.map(trial,keys))
    with (first.ROOT/'extended.csv').open() as f:
        entries.extend(csv.DictReader(f))
    data=[]
    for b in entries:
        key=int(b['r']),round(100*float(b['alpha'])),int(b['index'])
        row=json.loads(path(key).read_text())
        validate(key,row)
        ref=reference()[*key,'Ridge']
        assert ref['digest']==b['digest']==row['digest']
        assert int(b['limit'])==ITERS*ROUNDS
        assert int(b['before'])==int(ref['before'])
        if int(ref['parity']):
            assert int(b['iterations'])==int(ref['iterations']) and int(b['errors'])==int(ref['errors'])
        steps=row['methods']['Ridge']
        data.append(dict(r=key[0],alpha=key[1]/100,index=key[2],digest=b['digest'],
                  first_errors=int(ref['errors']),continuous_errors=int(b['errors']),
                  damped_errors=steps[-1]['errors'],continuous_iterations=int(b['iterations']),
                  damped_iterations=sum(u['iterations'] for u in steps),
                  study='low' if key[:2] in LOW else 'main'))
    write('continuous.csv',data)
    for pair in sorted(cells)+[None]:
        rows=[x for x in data if ((x['r'],round(x['alpha']*100))==pair if pair else x['study']=='main')]
        print(pair or 'main',len(rows),'blocks, failures at 20, 400 continuous, 20 x 20 damped',
              *(sum(x[col]>0 for x in rows) for col in ('first_errors','continuous_errors','damped_errors')))


if __name__=='__main__':control()
