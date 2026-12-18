"""Recalculate manuscript numbers from the team's data bundle, without loading models."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from math import isfinite
import sys

REFERENCE = json.loads(Path(__file__).with_name("report_values.json").read_text())


def observations(bundle, task, arm, field):
    if task == "hanabi4p":
        values = bundle[task][arm][field]
    elif task == "sts2_real_v2":
        rows = bundle[task][arm]
        values = [r["final"][field] for r in rows]
    elif arm == "hge_marl":
        history = bundle["smax"][task]["hge_marl_live"]
        if set(history) != {"0", "1", "2"}:
            raise ValueError(f"seed coverage error in {task} {arm}")
        values = [history[str(s)][-1][field] for s in range(3)]
    else:
        rows = bundle["smax"][task][arm]
        values = [r["final"][field] for r in rows]
    if len(values) != 3 or not all(isfinite(v) for v in values):
        raise ValueError(f"Invalid data for {task}/{arm}/{field}: {values}")
    return values


def main(path):
    bundle = json.loads(Path(path).read_text())
    out = csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["task","arm","metric","run0","run1","run2","mean","seed_sd","report","difference","within_rounding"])
    for task, arms in REFERENCE.items():
        for arm, metrics in arms.items():
            for field, target in metrics.items():
                xs = observations(bundle,task,arm,field)
                precision = 1 if field == "clr" or (field == "win_pct" and arm != "hge_marl") else 2
                diff = mean(xs) - target
                out.writerow([task,arm,field,*xs,round(mean(xs),7),round(stdev(xs),7),target,round(diff,7),
                              abs(diff) <= 0.5 * 10 ** -precision + 1e-9])


if __name__ == "__main__":
    main(sys.argv[1])
