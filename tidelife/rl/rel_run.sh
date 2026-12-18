#!/usr/bin/env bash
# One worker per idle card on the authorized sa1 host, new run directories only.
set -euo pipefail
cd "$(dirname "$0")/.."
tag="${1:-$(date +%Y%m%d-%H%M%S)}"
[[ "$tag" =~ ^[A-Za-z0-9_-]+$ ]]
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base="runs/rel-$tag"
hard="runs/rel-hard-$tag"
export REL_RESULTS="results/relations-$tag"
for f in "$base" "$hard" "$REL_RESULTS"; do
    if [[ -e "$f" ]]; then echo "Already exists $f" >&2; exit 1; fi
done
python3 -B rl/rel_test.py -v
mkdir -p "$base/src" "$hard"
cp rl/{rel_*,mixed_*.py,hge.py,coord.py,coord_eval.py,shoal.py,reef_analysis.py} "$base/src/"
python3 -uB rl/rel_launch.py "$base" train-joint rel_hge mlp_size rel_ptr rel_mlp mlp_pool joint_hge joint_mlp joint_ptr
python3 -uB rl/rel_launch.py "$base" train-local hge predict_hge ptr predict_ptr mappo ippo a2c predict_mappo
python3 -uB rl/rel_launch.py "$base" direct-teacher all
python3 -uB rl/rel_launch.py "$hard" hard-train rel_hge mlp_size mlp_pool rel_ptr rel_mlp
python3 -uB rl/rel_launch.py "$base" eval mixed
python3 -uB rl/rel_launch.py "$hard" eval hard
python3 -uB rl/rel_launch.py "$base" probe all
python3 -B rl/rel_analysis.py "$base" "$hard"
python3 -B rl/rel_probe.py "$base/probe"
python3 -uB rl/rel_launch.py "$base" check all
python3 -B rl/rel_check.py "$base/check"
python3 -B rl/rel_report.py
