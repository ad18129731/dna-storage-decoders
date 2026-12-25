"""Bundle reproducible sources, summarized and raw results. Exclude shared libraries."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
P=Path(__file__).resolve().parent
R=P.parent
def build():
    local=[f for f in P.rglob('*') if f.is_file() and f.suffix in {'.py','.txt','.md','.json','.csv'}]
    deps=['fast.py','kernels.cpp','build.sh','app_calc.py','experiment.py','tune.py','study.py','ldpc_gf256.py','channel_sim.py','composite_alphabet.py','posterior_run.py','pruning50/blocks.csv','cutoff_depth/blocks.csv','advisor/pruning_curve/benchmark/summary.csv','advisor/pruning_curve/benchmark/README.md','advisor/pruning_curve/benchmark/blocks.csv','advisor/pruning_curve/benchmark/paired.csv']
    for folder,files in [('posterior_suite','run'),('pruning50','run'),('fig14_all','run low depth build'),('posterior_waterfall','run')]:
        deps+=[folder+'/'+m+'.py' for m in ['__init__']+files.split()]
    complete=local+[R/p for p in deps]+list((R/'cutoff_depth/search').glob('*.json'))+list((R/'cache').glob('ldpc_N2048_M768_dv2_s[01].npz'))
    files={str(f.relative_to(R)):f for f in complete}
    out=P/'AGP-experiments.zip'
    with ZipFile(out,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        digest=[]
        for name,f in sorted(files.items()):
            v=f.read_bytes();z.writestr(name,v)
            digest.append(hashlib.sha256(v).hexdigest()+'  '+name)
        z.writestr('SHA256SUMS','\n'.join(digest)+'\n')
        z.writestr('README.md','Start with cutoff_lab/README.md. The experiment scripts run from this directory.\n')
    with ZipFile(out) as z:
        assert z.testzip()==None
        print(out,len(z.namelist()),out.stat().st_size)
if __name__=='__main__':build()
