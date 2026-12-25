"""Specialize the same native APP for additional read depths."""
import subprocess,sys
from . import ROOT,NEW
from fig14_all import DEPTHS


def compile_kernel(r):
    if not 30<=r<=200 or r in DEPTHS:raise ValueError(r)
    cpp=(ROOT.parent/'kernels.cpp').read_text()
    assert cpp.count('constexpr int R=100,')==cpp.count('// Same 256-point')==1
    app=cpp.split('// Same 256-point')[0]
    code=app.replace('constexpr int R=100,',f'constexpr int R={r},')
    code+='\nextern "C" int app_depth(){return R;}\n'
    dst=ROOT/f'kernels{r}.so'
    if dst.exists():
        print('Keeping',dst.name)
        return
    subprocess.run(['clang++','-std=c++17','-O3','-mcpu=native','-ffp-contract=off',
                   '-dynamiclib','-x','c++','-','-framework','Accelerate','-o',str(dst)],
                   input=code,text=True,check=True)
    print('Built',dst.name,flush=True)


if __name__=='__main__':
    for r in (list(map(int,sys.argv[1:])) or NEW):compile_kernel(r)
