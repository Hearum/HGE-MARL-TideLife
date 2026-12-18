#!/bin/bash
# Run this on sa1 after submitting the main queue. Wait for successful dependencies only.
set -euo pipefail
cd "$(dirname "$0")"/..
wait_for_success() {
    local name
    for name in "$@"; do
        for ((i=0; i<540; i++)); do
            if [[ -s jobs/$name/exit ]]; then break; fi
            sleep 10
        done
        [[ -s jobs/$name/exit && $(cat "jobs/$name/exit") == 0 ]] || return 1
    done
}
run_fresh() {
    local g=$1 group=$2 task=$3
    wait_for_success "eval-$group" "$group-s0" "$group-s1" "$group-s2" || return 1
    bash repro/job.sh "$g" "fresh-$group" jax repro/eval_jax.py "$task" --fresh --arms hge_marl > "logs/fresh-$group.log" 2>&1
}
pids=()
run_fresh 0 hanabi hanabi & pids+=("$!")
run_fresh 1 3s5z 3s5z_vs_3s6z & pids+=("$!")
run_fresh 2 smacv2 smacv2_10_units & pids+=("$!")
(
    wait_for_success eval-v74-scale sts2-s0 sts2-s1 sts2-s2 ippo-s0 ippo-s1 ippo-s2
    bash repro/job.sh 6 fresh-sts2 torch repro/eval_torch.py sts2 --fresh --as-trained > logs/fresh-sts2.log 2>&1
) & pids+=("$!")
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
echo "$(date -Is) failed=$failed"
exit "$failed"
