#!/bin/bash
# Run from the project root. One task per free, preselected physical GPU.
set -euo pipefail
cd "$(dirname "$0")"/..
root=$PWD
g=$1
name=$2
shift 2
[[ $g =~ ^[0-9]+$ && $name =~ ^[a-zA-Z0-9_.-]+$ ]]
mkdir -p jobs logs results
exec 8>"jobs/gpu-$g.lock"
flock -n 8 || exit 75
uuid=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader)
used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits)
active=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)
if [[ -n $active || $used -gt 100 ]]; then echo "GPU $g busy" >&2; exit 75; fi
out=$root/jobs/$name
mkdir "$out"
trap 'echo $? > "$out/exit"; date -Is > "$out/end"' EXIT
date -Is > "$out/start"
echo "$$ $g $uuid" > "$out/pid_gpu"
export CUDA_VISIBLE_DEVICES=$uuid OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=12 PYTHONNOUSERSITE=1
export PYTHONPATH="$root/work/hanabi_hge/vendor:$root/work:$root/work/hanabi_hge:$root/work/smax_hge"
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_autotune_level=0 JAX_PLATFORMS=cuda
jp=$root/jax-env/bin/python
export LD_LIBRARY_PATH="$root/jax-env/lib/python3.11/site-packages/mujoco:$(printf '%s:' /usr/local/lib/python3.10/dist-packages/nvidia/*/lib/)/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
task=$1
shift
case "$task" in
  hanabi) cmd=("$jp" -Bu work/hanabi_hge/train_hanabi.py --arm hge_marl --seeds "$1" --n_env 256 --rollout_len 128 --updates 1200 --eval_every 150 --out "$out");;
  smacv2_10_units|3s5z_vs_3s6z) cmd=("$jp" -Bu work/smax_hge/train_smax.py --map "$task" --arm hge_marl --seeds "$1" --n_env 64 --rollout_len 128 --updates 1000 --eval_every 100 --out "$out");;
  sts2) cmd=(/usr/bin/python3 -Bu work/sts2_real/algos/train_real.py --arm hge_marl --seeds "$1" --n_env 256 --steps 350 --threads 12 --out "$out");;
  jax) cmd=("$jp" -Bu "$@");;
  torch) cmd=(/usr/bin/python3 -Bu "$@");;
  *) exit 64;;
esac
export OUT=$out
printf '%q ' "${cmd[@]}" > "$out/command"
timeout -k 20 4800 "${cmd[@]}" > "$out/job.log" 2>&1
