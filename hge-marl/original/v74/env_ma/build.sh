set -eu
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -ffp-contract=off -fopenmp -shared -fPIC vector_ma.cpp -o vector_ma.so
