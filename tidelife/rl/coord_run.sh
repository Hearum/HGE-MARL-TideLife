#!/bin/sh
# Run on sa1 from the project root. Reuse only controls independent of learned rank sorting.
set -eu
out="$1"
if [ "$#" -eq 2 ]; then
    old=$(cd "$2" && pwd)
    mkdir -p "$out"
    for arm in plain_hge prior_hge energy_hge energy_ptr; do
        for seed in 103 211 307 419 523 631 743 857; do
            test -s "$old/$arm-$seed/final.pt"
            ln -s "$old/$arm-$seed" "$out/$arm-$seed"
        done
    done
    ln -s "$old" "$out/controls"
else
    python3 -uB rl/coord_launch.py "$out" train-base plain_hge prior_hge energy_hge energy_ptr
fi
python3 -uB rl/coord_launch.py "$out" train-order predict_hge predict_ptr predict_mappo learn_hge learn_ptr learn_mappo
if [ "$#" -eq 2 ]; then
    python3 -uB rl/coord_launch.py "$out" eval-main predict_hge predict_ptr predict_mappo off_predict_hge learn_hge learn_ptr learn_mappo
else
    python3 -uB rl/coord_launch.py "$out" eval-main predict_hge hge ptr mappo ippo a2c rule prior_hge predict_ptr predict_mappo energy_hge learn_hge off_predict_hge learn_mappo learn_ptr energy_ptr
fi
OPENBLAS_NUM_THREADS=1 python3 -uB rl/coord_analysis.py "$out"
