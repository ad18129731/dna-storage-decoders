"""Build APP only for smaller sample counts without changing the audited kernel."""
from . import ROOT, DEPTHS
import subprocess


def main():
    source = (ROOT.parent/'kernels.cpp').read_text()
    split = '// Same 256-point'
    if source.count(split) != 1 or source.count('constexpr int R=100,') != 1:
        raise RuntimeError('Inspect the kernel before specializing it')
    app = source.split(split)[0]
    for depth in DEPTHS[:-1]:
        text = app.replace('constexpr int R=100,',f'constexpr int R={depth},')
        text += '\nextern "C" int app_depth(){return R;}\n'
        path = ROOT/f'kernels{depth}.so'
        subprocess.run(['clang++','-std=c++17','-O3','-mcpu=native','-ffp-contract=off',
                        '-dynamiclib','-x','c++','-','-framework','Accelerate','-o',str(path)],
                       input=text,text=True,check=True)
        print('Built',path.name,flush=True)


if __name__=='__main__': main()
