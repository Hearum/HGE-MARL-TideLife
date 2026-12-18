#!/bin/bash
# Launch with bash repro/queue.sh in a new project directory.
# Existing successful jobs are skipped. Originals are never a destination.
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p jobs logs
run() {
    local gpu=$1 job=$2
    shift 2
    if [[ -d jobs/$job ]]; then
        for ((t=0; t<500; t++)); do
            if [[ -f jobs/$job/exit ]]; then
                [[ $(cat "jobs/$job/exit") == 0 ]] || return 1
                return 0
            fi
            sleep 10
        done
        return 1
    fi
    echo "$(date -Is) $gpu $job"
    bash repro/job.sh "$gpu" "$job" "$@" >"logs/$job.log" 2>&1 || return $?
}
lane() {
    case $1 in
        0|1|2)
            run "$1" "hanabi-s$1" hanabi "$1" || return 1
            run "$1" "ippo-s$1" torch work/sts2_real/algos/train_real.py --arm ippo --seeds "$1" --steps 350 --n_env 256 --threads 12 --out "$PWD/jobs/ippo-s$1" || return 1
            case $1 in
              0) run 0 eval-hanabi jax repro/eval_jax.py hanabi ;;
              1) run 1 eval-3s5z jax repro/eval_jax.py 3s5z_vs_3s6z ;;
              2) run 2 eval-smacv2 jax repro/eval_jax.py smacv2_10_units ;;
            esac ;;
        3|4)
            run "$1" "smacv2-s$(($1-3))" smacv2_10_units "$(($1-3))" || return 1
            run "$1" "sts2-s$(($1-2))" sts2 "$(($1-2))" ;;
        5)
            run 5 smacv2-s2 smacv2_10_units 2 || return 1
            run 5 eval-sts2-fixed torch repro/eval_torch.py sts2 || return 1
            run 5 eval-v74-scale torch repro/eval_torch.py scale ;;
        6)
            run 6 3s5z-s1 3s5z_vs_3s6z 1 || return 1
            run 6 sts2-s0 sts2 0 ;;
        7)
            run 7 3s5z-s0 3s5z_vs_3s6z 0 || return 1
            run 7 3s5z-s2 3s5z_vs_3s6z 2 ;;
    esac
}
pids=()
for g in 0 1 2 3 4 5 6 7; do
    lane "$g" &
    pids+=("$!")
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
echo "$(date -Is) failed=$failed"
exit "$failed"
