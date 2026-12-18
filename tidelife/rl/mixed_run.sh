#!/usr/bin/env bash
# Run from the project root on the dedicated sa1 host. Reproduction uses new directories.
set -euo pipefail
cd "$(dirname "$0")/.."
tag="${1:-$(date +%Y%m%d-%H%M%S)}"
[[ "$tag" =~ ^[A-Za-z0-9_-]+$ ]]
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MIXED_EQUAL_ROOT="runs/mixed-$tag"
parcel="runs/parcel-$tag"
export MIXED_RESULTS="results/mixed-$tag"
for folder in "$MIXED_EQUAL_ROOT" "$parcel" "$MIXED_RESULTS"; do
    if [[ -e "$folder" ]]; then echo "Already exists $folder" >&2; exit 1; fi
done
python3 -B rl/mixed_test.py -v
for folder in "$MIXED_EQUAL_ROOT" "$parcel"; do
    mkdir -p "$folder/src"
    cp rl/mixed*.py rl/mixed_run.sh rl/{coord,coord_eval,hge,shoal,reef_analysis}.py "$folder/src/"
    python3 -uB rl/mixed_launch.py "$folder" train-base hge predict_hge ptr predict_ptr mappo ippo a2c predict_mappo
    python3 -uB rl/mixed_launch.py "$folder" train-joint joint_hge joint_ptr joint_mlp
    python3 -uB rl/mixed_launch.py "$folder" eval all
    python3 -uB rl/mixed_launch.py "$folder" direct all
done
python3 -B rl/mixed_analysis.py "$MIXED_EQUAL_ROOT" "$parcel"
python3 -B rl/mixed_controls.py "$MIXED_EQUAL_ROOT" "$parcel"
python3 -uB rl/mixed_launch.py "$parcel" verify all
python3 -B rl/mixed_verify.py "$parcel/verify"
python3 -uB rl/mixed_launch.py "$parcel" example all
python3 -B rl/mixed_example.py "$parcel/example"
python3 -B rl/mixed_report.py
