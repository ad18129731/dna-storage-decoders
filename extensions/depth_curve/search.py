"""Screen first, second and later-round schedules with exact common-prefix reuse."""
import hashlib,json,math
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from time import perf_counter as now
from . import NEW
from .model import ROOT,cutoff,install,sample,save,fast,np
from posterior_suite.run import update
from pruning50.run import protocol as legacy_protocol

ANCHORS=(30,50,100,150,200)
SCALES={30:(3,7,11),40:(20,40,50),50:(70,85,95),75:(80,95,105),100:(95,110,120),
        125:(100,120,135),150:(100,130,145),175:(100,130,145),200:(100,130,150)}
TRAIN=8
FRESH=20
WORKERS=5
RAW=ROOT/'train'
BASE=(97,97,97)
RELAX=(97,99.9,99.9)


def schedule_name(p):
    return '/'.join(f'{q:.8g}' for q in p) if p else 'D-APP'


def candidates(r):
    low=r<=50
    first=(97,99,99.5,99.9,99.95) if low else (90,94,96,97,98,99,99.9)
    result=[]
    for q in first:
        result.extend([(q,q,q),(q,99.9,99.9),(q,99,99.9)])
    for q in ((97,99.5,99.9) if low else (94,97,98)):
        result.extend([(q,97,99.9),(q,99,99)])
        if low:result.append((q,99.9,99.95))
    return list(dict.fromkeys(result))


def train_keys():
    rng=np.random.default_rng(730987)
    result=[]
    for i in range(3100,3100+TRAIN):
        group=[(r,a,i) for r in ANCHORS for a in SCALES[r]]
        rng.shuffle(group)
        result+=group
    return result


def check_paths(paths):
    for h in paths.values():
        assert 1<=len(h)<=20 and (len(h)==20 or h[-1]['ok'])
        for j,u in enumerate(h):
            assert all(math.isfinite(v) for v in u.values()) and u['seconds']>0
            assert 0<=u['errors']<=2048 and u['ok'] in (0,1) and 1<=u['it']<=20
            assert (u['ok'] and j==len(h)-1) or (not u['ok'] and u['it']==20 and u['errors'])


def train(key):
    r,a,i=key
    code,cfg,x,w=sample(*key)
    opts=candidates(r)
    params={q:(cfg[0],cfg[1],{'agp':cutoff(r,a,q)}) for p in opts for q in p}
    rng=np.random.default_rng([400959,r,a,i])
    paths={}
    def walk(subset,history,cache,state):
        if history and (history[-1]['ok'] or len(history)==20):
            for p in subset:paths[schedule_name(p)]=history
            return
        rd=min(len(history),2)
        next_q=sorted(set(p[rd] for p in subset))
        rng.shuffle(next_q)
        for q in next_q:
            group=[p for p in subset if p[rd]==q]
            # Read-dependent cache entries are immutable after the first pass.
            local={} if not history else cache
            config=params[q]
            t=now()
            prior=None if state is None else update(*state,True)
            gamma,_,_,_=fast.inner(w,config,'agp',prior,local)
            y,ok,it,ext=fast.decode(code,gamma,20)
            elapsed=now()-t
            row=dict(seconds=elapsed,it=int(it),ok=int(ok),errors=int((y!=x).sum()))
            walk(group,history+[row],local,(gamma,ext,prior))
    walk(opts,[],None,None)
    return dict(key=list(key),paths=paths)


def check_train(key,d):
    assert list(key)==d['key']
    paths=d['paths']
    opts=candidates(key[0])
    assert set(paths)=={schedule_name(p) for p in opts}
    check_paths(paths)
    seen={}
    for p in opts:
        h=paths[schedule_name(p)]
        for j,u in enumerate(h[:2]):
            assert seen.setdefault(p[:j+1],u)==u


def signature(files=()):
    legacy=legacy_protocol()
    files=['__init__.py','model.py','build.py','search.py','pilot.py','pilot.csv','check.py',
           'depth_checks.csv',*(f'kernels{r}.so' for r in NEW),*files]
    for file in files:
        legacy['inputs']['depth_curve/'+file]=hashlib.sha256((ROOT/file).read_bytes()).hexdigest()
    legacy.update(r=list(ANCHORS),scales={str(r):list(SCALES[r]) for r in ANCHORS},
                  methods={str(r):list(map(schedule_name,candidates(r))) for r in ANCHORS},
                  per_scale=TRAIN,indices=[3100,3100+TRAIN-1],
                  stream='[481203,a,index,r], omitting r at 100 reads',
                  selection='fewest training block errors, then minimum total measured time',
                  timing='common prefixes shared in training, charged to every policy',workers=WORKERS)
    return legacy


def path(folder,k):
    return folder/('%03d-%03d-%04d.json'%k)


def batch(folder,keys,sig,job,check):
    if not __debug__:raise RuntimeError('Enable assertions')
    assert len(set(keys))==len(keys)
    folder.mkdir(exist_ok=True)
    manifest=folder/'protocol.json'
    if manifest.exists():assert json.loads(manifest.read_text())==sig
    else:
        assert not list(folder.glob('*.json'))
        save(manifest,sig)
    todo=[]
    for key in keys:
        f=path(folder,key)
        if f.exists():check(key,json.loads(f.read_text()))
        else:todo.append(key)
    print(folder.name,len(todo),'pending of',len(keys),flush=True)
    if not todo:return
    start=now()
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn'),initializer=install) as pool:
        active={pool.submit(job,key):key for key in todo}
        for j,fut in enumerate(as_completed(active),1):
            k=active[fut]
            d=fut.result()
            check(k,d)
            save(path(folder,k),d)
            if j in (1,5,len(todo)) or not j%20:
                print(j,len(todo),round(now()-start,1),'seconds',flush=True)
    save(ROOT/(folder.name+'-time-%d.json'%len(todo)),dict(blocks=len(todo),seconds=now()-start,workers=WORKERS))


if __name__=='__main__':batch(RAW,train_keys(),signature(),train,check_train)
