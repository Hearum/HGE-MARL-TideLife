#!/bin/sh
# Optional argument is the PID of a live run to resume after it exits.
set -eu
cd "$(dirname "$0")/.."
if [ "$#" -gt 0 ]; then
    while kill -0 "$1" 2>/dev/null; do sleep 30; done
fi
nice -n 15 node rl/reef_eval.mjs runs/reef-v1 runs/reef-test 8 42 3600
python3 -B rl/reef_analysis.py runs/reef-v1 runs/reef-test
