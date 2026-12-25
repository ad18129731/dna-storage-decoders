#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
PY="${PY:-python3}"
if [ ! -e kernels.so ]; then sh build.sh; fi
clang++ -std=c++17 -O3 -dynamiclib audit/direct.cpp -o audit/direct.so
clang++ -std=c++17 -O3 -mcpu=native -ffp-contract=fast -dynamiclib kernels.cpp -framework Accelerate -o audit/fma.so
"$PY" -u audit_app.py | tee audit/app.log
"$PY" -u verify.py | tee audit/reference.log
for name in ldpc channel real_ldpc pruning undetected linked sensitivity; do
  "$PY" -u "audit/$name.py" | tee "audit/$name.log"
done
"$PY" audit/replay.py
"$PY" audit/records.py | tee audit/records.log
"$PY" audit/inner_mi.py
