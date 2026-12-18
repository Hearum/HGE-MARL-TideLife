"""Cross-check policy outcomes by episode index and key, independently of mean rounding."""
from pathlib import Path
import json
import numpy as np

root=Path(__file__).resolve().parents[1]
jobs=root/"jobs"
output={}
for group in ("3s5z","smacv2","hanabi"):
    records=[]
    for s in range(3):
        for metric in (["sp","xp"] if group=="hanabi" else ["win_pct"]):
            name=f"hge_marl_{metric}_{s}.npz"
            with np.load(jobs/f"eval-{group}"/name) as a, np.load(jobs/f"fresh-{group}"/name) as b:
                assert a["done"].all() and b["done"].all()
                assert np.array_equal(a["episode"],b["episode"])
                records.append(dict(seed_idx=s,metric=metric,n=len(a["episode"]),
                       changed_scores=int((a["score"]!=b["score"]).sum())))
    output[group]=records

def compare_sts(first,second,arms):
    data=[]
    for arm in arms:
        for s in range(3):
            f=f"{arm}_{s}.npz"
            with np.load(jobs/first/f) as a, np.load(jobs/second/f) as b:
                assert np.array_equal(a["keys"],b["keys"])
                before=a["stats"]
                after=b["stats"]
                data.append(dict(arm=arm,seed_idx=s,n=len(before),
                    changed_clear=int((before[:,5]!=after[:,5]).sum()),
                    changed_score=int((before[:,:4]!=after[:,:4]).any(axis=-1).sum()),
                    mean_delta_score=float((after[:,:4].astype(float)-before[:,:4]).mean()),
                    mean_delta_clear_pp=float((after[:,5]-before[:,5]).mean()*100)))
    return data

output["same_checkpoint_mode_change"]=compare_sts("eval-sts2-clean","eval-sts2-fixed",["hge_marl","ippo"])
output["same_checkpoint_reset_change"]=compare_sts("eval-sts2","eval-sts2-fixed",["hge_marl","ippo"])
if (jobs/"legacy-fixed-test/metrics.json").is_file():
    output["orig_training_to_fixed_training"]=compare_sts("legacy-fixed-test","fresh-sts2",["hge_marl"])
output["fixed_ippo_to_hge"]=[]
for s in range(3):
    with np.load(jobs/f"fresh-sts2/ippo_{s}.npz") as a, np.load(jobs/f"fresh-sts2/hge_marl_{s}.npz") as b:
        assert np.array_equal(a["keys"],b["keys"])
        delta=b["stats"].astype(float)-a["stats"]
        output["fixed_ippo_to_hge"].append(dict(seed_idx=s, n=len(delta),
            mean_score_gain=float(delta[:,:4].mean()),mean_clear_gain_pp=float(delta[:,5].mean()*100),
            hge_only=int((delta[:,5]==1).sum()),ippo_only=int((delta[:,5]==-1).sum())))
(root/"results/paired.json").write_text(json.dumps(output,indent=2)+"\n")
print({g:sum(r["changed_scores"] for r in output[g]) for g in ("3s5z","smacv2","hanabi")})
print(output["fixed_ippo_to_hge"])
