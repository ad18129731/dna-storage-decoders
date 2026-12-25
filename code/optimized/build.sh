clang++ -std=c++17 -O3 -mcpu=native -ffp-contract=off -dynamiclib kernels.cpp -framework Accelerate -o kernels.so
