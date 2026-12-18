"""Standard library checks on the compact copy. Run from any directory."""
import csv,hashlib,json,math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from audit_bundle import observations, REFERENCE

root=Path(__file__).resolve().parents[1]
d=root/"results"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read_table(name):
    with (d/name).open() as f: return list(csv.DictReader(f))

for where in ("original","work"):
    count=0
    for line in (d/f"{where}.sha256").read_text().splitlines():
        h,file=line.split("  ",1)
        p=root/where/file
        if p.is_file():
            assert h==sha(p),p
            count+=1
    print(where,count,"files verified")
    assert count>0
figs=json.loads((d/"figures.json").read_text())
assert len(figs)==6
for name,pair in figs.items():
    assert sha(root/"reference/figures"/name)==pair[0]==pair[1],name
bundle=json.loads((root/"original/final_report_bundle/all_metrics.json").read_text())
entries=read_table("bundle.csv")
targets={(task,arm,k) for task,arms in REFERENCE.items() for arm,metrics in arms.items() for k in metrics}
for r in entries:
    label=r["task"],r["arm"],r["metric"]
    targets.remove(label)
    x=observations(bundle,*label)
    assert [float(r[f"run{i}"]) for i in range(3)]==x
    assert math.isclose(mean(x),float(r["mean"]),abs_tol=1e-7)
    assert r["within_rounding"]=="True"
assert not targets
print("6 figure hashes and",len(entries),"reported metrics verified")
groups=defaultdict(dict)
def key(r):return tuple(r[k] for k in ("source","task","arm","metric"))
for r in read_table("per_seed.csv"):
    g=groups[key(r)]
    assert r["seed_idx"] not in g
    g[r["seed_idx"]]=float(r["value"])
for r in read_table("comparison.csv"):
    g=groups.pop(key(r))
    assert int(r["count"])==len(g) and math.isclose(mean(g.values()),float(r["mean"]),abs_tol=1e-10)
assert not groups
assert not any(p.is_file() for p in root.rglob("*") if p.suffix in {".pkl",".pt",".npz",".so"})
cover=json.loads((d/"coverage.json").read_text())
if cover["primary_complete"]:
    assert cover["training_jobs"]>=15 and all(k.startswith("legacy") for k in cover["missing"])
    ck=read_table("checkpoints.csv")
    assert len(ck)==cover["training_jobs"]
    assert sum(r["same_bytes"]=="True" for r in ck)==cover["byte_matches"]
    assert all((root/"jobs"/r["job"]/"exit").read_text().strip()=="0" for r in read_table("timings.csv"))
print("Complete:",cover["complete"],"| jobs verified:",cover["jobs"])
