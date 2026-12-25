#!/bin/bash
set -eu
g++ -O3 -std=c++17 -march=native -mprefer-vector-width=512 -fPIC -shared kernels.cpp -o kernels.so -lmvec -lm
