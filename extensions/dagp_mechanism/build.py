"""Build an APP variant that retains full-alphabet output under screened alignment."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
source = (ROOT.parent / 'kernels.cpp').read_text()
old = 'if(pass)output(tab,evidence,gamma+i*Q);'
new = '''if(pass){
            Recipes emit;
            double uniform[Q];
            std::fill(uniform, uniform+Q, 1.0/Q);
            emit.load(uniform,T);
            output(emit,evidence,gamma+i*Q);
        }'''
assert source.count(old) == 1
# Keep every other kernel operation identical, including drift and reduction order.
path = ROOT / 'full_output.cpp'
path.write_text(source.replace(old, new))
subprocess.run(['clang++','-std=c++17','-O3','-mcpu=native','-ffp-contract=off',
                '-dynamiclib',str(path),'-framework','Accelerate','-o',
                str(ROOT / 'full_output.so')], check=True)
