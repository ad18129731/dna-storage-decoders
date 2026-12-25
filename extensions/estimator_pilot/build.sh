set -eu
cd "$(dirname "$0")"
clang++ -O3 -std=c++17 -mcpu=native -ffp-contract=off -dynamiclib fit.cpp -framework Accelerate -o fit.so
