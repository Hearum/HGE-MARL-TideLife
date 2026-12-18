"""Evaluate frozen PyTorch checkpoints, retaining per-key results on the server."""
import argparse, json, os
from pathlib import Path
import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
out = Path(os.environ["OUT"])
parser = argparse.ArgumentParser()
parser.add_argument("task", choices=["sts2", "v74","scale"])
parser.add_argument("--offset", type=int, default=0)
parser.add_argument("--stride", type=int, default=1)
parser.add_argument("--as-trained",action="store_true",help="Match the mode in train_one, still under inference_mode")
parser.add_argument("--legacy",action="store_true",help="Evaluate historical-code retrains after deterministic reset")
parser.add_argument("--fresh", action="store_true")
args = parser.parse_args()
device = torch.device("cuda")
assert torch.cuda.is_available()
rows = []
def record(row):
    print(json.dumps(row), flush=True)
    rows.append(row)
    (out/"metrics.json").write_text(json.dumps(rows,indent=2))

if args.task == "sts2":
    from sts2_real.algos import train_real as tr
    tr.env.set_threads(12)
    n, key = 2048, 9500000
    def rules(mode):
        w=tr.env.StS2RealBatch(n)
        w.reset(key, ctrl_mask=15)
        for _ in range(1100):
            *_, done=w.step(w.heuristic_actions(mode))
            if done.all(): break
        assert done.all()
        return w.stats()
    def save(arm, seed, result, acc):
        assert result.shape == (n,12) and np.isfinite(result).all()
        np.savez_compressed(out/f"{arm}_{seed}.npz", stats=result, keys=np.arange(key,key+n))
        record(dict(arm=arm,seed_idx=seed,first=key,n=n,
                    score=float(result[:,:4].mean()),clr=float(result[:,5].mean()*100),
                    clears=int(result[:,5].sum()),belief=acc))
    if not (args.fresh or args.legacy) and args.offset == 0:
        for mode in (0,1): save(["selfish","coop"][mode],None,rules(mode),None)
    arms = ["hge_marl","ippo"] if args.fresh else ["hge_marl","hge_nodual","hge_nobelief","ippo","rippo","mappo","liam","coma"]
    if args.legacy: arms=["hge_marl"]
    for arm in arms:
        for s in range(3)[args.offset::args.stride]:
            job="ippo" if arm=="ippo" else "sts2"
            folder = root/f"jobs/{job}-s{s}" if args.fresh else root/"original/sts2_real/runs/real_v2"
            if args.legacy: folder=root/f"jobs/legacy-s{s}"
            data=torch.load(folder/f"{arm}-s{s}.pt", map_location=device,weights_only=True)
            assert (data["arm"],data["seed_idx"]) == (arm,s)
            net=tr.build_net(arm).to(device)
            net.load_state_dict(data["state_dict"])
            net.train(args.as_trained)
            save(arm,s,*tr.evaluate_real(net,key,n,device))
else:
    from v74.algos import eval_ma as ev
    ev.env_ma.set_threads(12)
    n=2048
    for name,tag,step,seeds in [("ebmarl_gen","v2_clean",450,5),("ebmarl_single","v2_clean",450,5),
                                ("mappo_single","v2_clean",450,5),("rippo_single","v2_clean",450,5),
                                ("mappo","main",300,5),("rippo","main",300,5),("ebmarl_single","v2_scale",900,3),("mappo_single","v2_scale",900,3)]:
        if (args.task == "scale") != (tag == "v2_scale"): continue
        for s in range(seeds)[args.offset::args.stride]:
            ckpt = root/f"original/v74/runs/{tag}/weights/{name}-s{s}-step{step}.pt"
            net = ev.load_net(name,ckpt,device)
            result={}
            if tag == "v2_clean" or tag == "v2_scale":
                result["prog_v73"] = ev.eval_single_seat(net,1356000000,n,False,device)["ego"]
                result["cem_v73"] = ev.eval_single_seat(net,1357000000,n,True,device)["ego"]
            result["team_4seat"] = ev.eval_four_seat_nets([net]*4,1390000000,n,device)["ego"]
            assert all(x.shape==(n,) and np.isfinite(x).all() for x in result.values())
            np.savez_compressed(out/f"{name}_{step}_{s}.npz",**result)
            record(dict(arm=name,step=step,seed_idx=s,n=n,**{k:float(x.mean()) for k,x in result.items()}))
