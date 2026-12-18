set -eu
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -ffp-contract=off -fopenmp -shared -fPIC sts2_real.cpp -o sts2_real.so
