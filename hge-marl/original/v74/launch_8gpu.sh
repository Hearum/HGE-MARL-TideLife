#!/usr/bin/env bash
set -euo pipefail
cd ~/tidecompare_1214/v74
mkdir -p runs/main/logs

ARMS=(ippo rippo mappo mappo_mix dhpb_4seat dhpb_mix dhpb_nobelief dhpb_nodual)
for gpu in 0 1 2 3 4 5 6 7; do
    arm="${ARMS[$gpu]}"
    c0=$((gpu * 16))
    c1=$((c0 + 15))
    CUDA_VISIBLE_DEVICES=$gpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=14 \
        nohup taskset -c ${c0}-${c1} python3 -B algos/train_ma.py \
            --arm "$arm" --seeds 0 1 2 3 4 --steps 300 --threads 14 --out runs/main \
            > "runs/main/logs/${arm}.log" 2>&1 < /dev/null &
    echo "LAUNCHED gpu=${gpu} cpus=${c0}-${c1} arm=${arm} pid=$!"
done
