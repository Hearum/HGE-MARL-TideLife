#!/bin/bash
# Diagnostic re-training with the unmodified historical environment.
set -euo pipefail
cd "$(dirname "$0")"/..
wait_ok() {
  for ((i=0; i<360; i++)); do
    if test -s "jobs/$1/exit"; then test "$(cat "jobs/$1/exit")" = 0; return; fi
    sleep 10
  done
  return 1
}
one() {
    local g=$1 s=$2
    if [[ -n ${3:-} ]]; then wait_ok "$3" || return 1; fi
    if [[ -d jobs/legacy-s$s ]]; then wait_ok "legacy-s$s"; return; fi
    bash repro/job.sh "$g" "legacy-s$s" torch original/sts2_real/algos/train_real.py --arm hge_marl --seeds "$s" --steps 350 --n_env 256 --threads 12 --out "$PWD/jobs/legacy-s$s" >"logs/legacy-s$s.log" 2>&1
}
one 5 0 eval-v74-scale & first=$!
one 0 1 fresh-hanabi & second=$!
one 2 2 fresh-smacv2 & third=$!
wait "$first"
wait "$second"
wait "$third"
bash repro/job.sh 2 legacy-fixed-test torch repro/eval_torch.py sts2 --legacy --as-trained >logs/legacy-fixed-test.log 2>&1
