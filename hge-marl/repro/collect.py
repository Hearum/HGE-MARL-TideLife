"""Verify per-job coverage on sa1 and publish compact, recomputable records."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
import numpy as np

root = Path(__file__).resolve().parents[1]
jobs, results, original = root/"jobs",root/"results",root/"original"
parser=argparse.ArgumentParser()
parser.add_argument("--partial",action="store_true")
args=parser.parse_args()
maps={"3s5z":"3s5z_vs_3s6z","smacv2":"smacv2_10_units"}
seeds=[103,211,307]
arms=["hge_marl","ippo_rnn","mappo","liam"]
sts_arms=["hge_marl","hge_nodual","hge_nobelief","ippo","mappo","rippo","liam","coma"]
records=[]
missing=[]
stopped=[]
manifest=[]
checked_samples=0
tasks_done=[]
times=[]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def ready(name):
    d=jobs/name
    if (d/"cancelled").exists():
        stopped.append(name)
        return False
    if not (d/"exit").is_file():
        missing.append(name)
        return False
    assert (d/"exit").read_text().strip()=="0",name
    tasks_done.append(name)
    times.append(dict(job=name,started=(d/"start").read_text().strip(),ended=(d/"end").read_text().strip(),
                      gpu=(d/"pid_gpu").read_text().split()[1] if (d/"pid_gpu").exists() else "CPU"))
    return True

def read(name):
    return json.loads((jobs/name/"metrics.json").read_text())

def put(source,task,arm,metric,s,value,n):
    assert np.isfinite(value)
    records.append(dict(source=source,task=task,arm=arm,metric=metric,seed_idx=s,value=float(value),n=n))

def table(file,rows):
    if not rows: return
    with (results/file).open("w") as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def verify_training(group,s):
    name=f"{group}-s{s}"
    if not ready(name): return
    folder=jobs/name
    arm="ippo" if group=="ippo" else "hge_marl"
    if group in maps:
        task=maps[group]
        folder/=task
        budget,interval,n,metrics=1000,100,512,("win_pct",)
        refs=list((original/"smax_hge/runs").glob(f"smax_v1*/{task}/{arm}-s{s}.pkl"))
        suffix="pkl"
    elif group=="hanabi":
        task="hanabi4p"
        budget,interval,n,metrics=1200,150,1024,("eval_score",)
        refs=[original/f"hanabi_hge/runs/hanabi4p_v1/{arm}-s{s}.pkl"]
        suffix="pkl"
    else:
        task="sts2_real_v2"
        budget,interval,n,metrics=350,50,2048,("score","clr")
        refs=[original/f"sts2_real/runs/real_v2/{arm}-s{s}.pt"]
        suffix="pt"
    [run]=json.loads((folder/f"summary_{arm}.json").read_text())
    assert (run["arm"],run["seed_idx"])==(arm,s) and run["final"]==run["curve"][-1],name
    assert [x.get("step",x.get("upd")) for x in run["curve"]]==list(range(interval,budget+1,interval)),name
    assert run.get("map",task)==task
    for key in metrics:
        put("legacy_training_log" if group=="legacy" else "training_log",task,arm,"sp" if key=="eval_score" else key,s,run["final"][key],n)
    ckpt=folder/f"{arm}-s{s}.{suffix}"
    assert refs and len({digest(r) for r in refs})==1,(name,refs)
    orig_sha=digest(refs[0])
    new_sha=digest(ckpt)
    manifest.append(dict(job=name,seed=seeds[s],budget=budget,model=str(ckpt.relative_to(root)),
                         original=str(refs[0].relative_to(root)),sha256=new_sha,original_sha256=orig_sha,
                         same_bytes=new_sha==orig_sha))

def verify_jax(prefix,group):
    global checked_samples
    job=f"{prefix}-{group}"
    if not ready(job):return
    data=read(job)
    ha=group=="hanabi"
    task="hanabi4p" if ha else maps[group]
    n=1024 if ha else 512
    expected={(arm,s,m) for arm in (["hge_marl"] if prefix=="fresh" else arms)
              for s in range(3) for m in (["sp","xp"] if ha else ["win_pct"])}
    for r in data:
        arm,s,m=r["arm"],r["seed_idx"],r["metric"]
        expected.remove((arm,s,m))
        assert r["task"]==("hanabi" if ha else task)
        assert r["n"]==r["done"]==n
        assert r["key"]==(99999 if ha else 55555)+s
        p=4 if ha else 8 if group=="3s5z" else 10
        assert r["seats"]==([(s+i)%3 for i in range(p)] if m=="xp" else [s]*p)
        with np.load(jobs/job/f"{arm}_{m}_{s}.npz") as z:
            assert np.array_equal(z["episode"],np.arange(n)) and z["done"].all()
            assert z["score"].shape==(n,) and np.isfinite(z["score"]).all()
            assert float(z["score"].mean())*(1 if ha else 100)==r["value"]
        put({"check":"archive_cpu","eval":"archive_gpu","fresh":"retrained_gpu"}[prefix],task,arm,m,s,r["value"],n)
        checked_samples+=n
    assert not expected,(job,expected)

def verify_sts(job,source):
    global checked_samples
    if not ready(job): return
    fresh=job.startswith("fresh")
    expected={(arm,s) for arm in (["hge_marl","ippo"] if fresh else sts_arms) for s in range(3)}
    if not fresh:expected.update({("selfish",None),("coop",None)})
    if job=="legacy-fixed-test":expected={("hge_marl",i) for i in range(3)}
    for r in read(job):
        arm,s,n=r["arm"],r["seed_idx"],r["n"]
        expected.remove((arm,s))
        assert n==2048 and r["first"]==9500000
        with np.load(jobs/job/f"{arm}_{s}.npz") as z:
            assert np.array_equal(z["keys"],np.arange(9500000,9500000+n))
            a=z["stats"]
            assert a.shape==(n,12) and np.isfinite(a).all()
            assert np.isin(a[:,5],[0.,1.]).all() and int(a[:,5].sum())==r["clears"]
            assert float(a[:,:4].mean())==r["score"] and r["clr"]==100*r["clears"]/n
        for metric in ("score","clr"):put(source,"sts2_real_v2",arm,metric,s,r[metric],n)
        checked_samples+=n
    assert not expected,expected

def verify_v74():
    global checked_samples
    for job in ("eval-v74","eval-v74-scale"):
        if not ready(job): continue
        if job=="eval-v74":
            expected={(a,step,s) for a,step in [("ebmarl_gen",450),("ebmarl_single",450),
                      ("mappo_single",450),("rippo_single",450),("mappo",300),("rippo",300)] for s in range(5)}
        else:
            expected={(a,900,s) for a in ["ebmarl_single","mappo_single"] for s in range(3)}
        for r in read(job):
            a,step,s,n=r["arm"],r["step"],r["seed_idx"],r["n"]
            if job=="eval-v74" and step==900:
                # The first audit checked the published one-seed row too. Do not count it twice.
                assert (a,s)==("ebmarl_single",0)
                continue
            expected.remove((a,step,s))
            assert n==2048
            with np.load(jobs/job/f"{a}_{step}_{s}.npz") as z:
                for k in (["team_4seat"] if step==300 else ["team_4seat","prog_v73","cem_v73"]):
                    assert z[k].shape==(n,) and np.isfinite(z[k]).all() and float(z[k].mean())==r[k]
                    put("archive_gpu",f"v74_{step}",a,k,s,r[k],n)
                    checked_samples+=n
        assert not expected,expected

for group in [*maps,"hanabi","sts2","ippo","legacy"]:
    for s in range(3): verify_training(group,s)
for prefix in ["check","eval","fresh"]:
    for group in [*maps,"hanabi"]:verify_jax(prefix,group)
for job,source in [("eval-sts2","archive_unpatched_eval"),("eval-sts2-clean","archive_zeroed_train"),
                   ("eval-sts2-fixed","archive_zeroed_eval"),("fresh-sts2","retrained_gpu"),("legacy-fixed-test","legacy_zeroed_train")]:
    verify_sts(job,source)
verify_v74()
if (missing or stopped) and not args.partial:raise RuntimeError((missing,stopped))
groups=defaultdict(dict)
for r in records:
    key=tuple(r[k] for k in ("source","task","arm","metric"))
    assert r["seed_idx"] not in groups[key],key
    groups[key][r["seed_idx"]]=r["value"]
summary=[]
for (source,task,arm,metric),by_seed in sorted(groups.items()):
    values=[by_seed[s] for s in sorted(by_seed)]
    summary.append(dict(source=source,task=task,arm=arm,metric=metric,count=len(values),
                        mean=mean(values),sample_sd=stdev(values) if len(values)>1 else "",
                        **{f"s{s}":by_seed.get(s,"") for s in range(5)}))
table("per_seed.csv",records)
table("comparison.csv",summary)
table("checkpoints.csv",manifest)
table("timings.csv",times)
report=dict(complete=not (missing or stopped),jobs=len(tasks_done),missing=missing,stopped=stopped,
            primary_complete=not [x for x in (missing+stopped) if not x.startswith("legacy")],
            training_jobs=len(manifest),byte_matches=sum(m["same_bytes"] for m in manifest),
            unique_groups=len(summary),checked_evaluation_rows=checked_samples,
            gpus=sorted({s["gpu"] for s in times}-{"CPU"}))
print(json.dumps(report,indent=2))
(results/"coverage.json").write_text(json.dumps(report,indent=2)+"\n")
