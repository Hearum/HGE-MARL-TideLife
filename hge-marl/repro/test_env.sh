#!/bin/bash
# Compare original and patched environment behaviour without occupying a GPU.
set -euo pipefail
cd "$(dirname "$0")"/..
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/work/hanabi_hge/vendor:$PWD/work/hanabi_hge:$PWD/work/smax_hge"
export LD_LIBRARY_PATH="$PWD/jax-env/lib/python3.11/site-packages/mujoco:${LD_LIBRARY_PATH:-}"
taskset -c 0-7 jax-env/bin/python -B repro/test_hanabi.py
PYTHONPATH=$PWD/work /usr/bin/python3 -B repro/test_reset.py
taskset -c 0-7 jax-env/bin/python -B repro/test_symmetry.py
