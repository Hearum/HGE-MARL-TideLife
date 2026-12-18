#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/work/hanabi_hge/vendor:$PWD/work/hanabi_hge:$PWD/work/smax_hge"
export LD_LIBRARY_PATH="$PWD/jax-env/lib/python3.11/site-packages/mujoco:${LD_LIBRARY_PATH:-}"
export OUT=$PWD/jobs/$1
cpus=$2
shift 2
mkdir "$OUT"
trap 'echo $? > "$OUT/exit"; date -Is > "$OUT/end"' EXIT
date -Is > "$OUT/start"
echo "$$ $cpus" > "$OUT/pid_cpu"
timeout -k 10 3000 taskset -c "$cpus" jax-env/bin/python -Bu repro/eval_jax.py "$@" > "$OUT/job.log" 2>&1
