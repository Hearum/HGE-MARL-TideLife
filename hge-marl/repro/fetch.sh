#!/bin/bash
# Fetch only small, named result and log files. No weights or raw trajectories.
set -euo pipefail
cd "$(dirname "$0")"/..
remote=/home/shm/experiments/hge-marl-1216
[[ $# == 0 || ( $# == 1 && $1 == --partial ) ]] || exit 64
ssh -o BatchMode=yes sa1 "cd $remote && python3 -B repro/collect.py ${1:-}"
ssh -o BatchMode=yes sa1 'cd /home/shm/experiments/hge-marl-1216 && find jobs results -type f | grep -E "^jobs/[a-zA-Z0-9_-]+/([a-zA-Z0-9_]+/)?(metrics.json|cancelled|start|end|exit|job.log|pid_gpu|pid_cpu|command|summary_[a-z_]+.json)$|^results/[a-zA-Z0-9_-]+\.(sha256|json|csv)$" | tar -cf - -T -' | tar -xf -
