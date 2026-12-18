import os, sys, time, json, argparse
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import env_ma
from algos.models import build_model
from algos.models_v2 import build_model_v2

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = True


def load_net(arm: str, ckpt_path: Path, device: torch.device):
    try:
        net = build_model(arm).to(device)
    except ValueError:
        net = build_model_v2(arm).to(device)
    data = torch.load(ckpt_path, map_location=device, weights_only=True)
    net.load_state_dict(data["state_dict"])
    net.eval()
    return net


@torch.inference_mode()
def eval_single_seat(net, first_key: int, n: int, transfer: bool, device: torch.device):
    """Evaluate 1 focal agent vs 3 NPCs (program or frozen V72 CEM) across all 3 groups."""
    world = env_ma.WorldMA(n)
    ego_scores_g = []
    mate_scores_g = []
    wins_g = []
    aid_g = []
    big_g = []
    gift_g = []

    for g in range(3):
        obs, _, seat, _ = world.reset_single(first_key, group=g, transfer=transfer)
        h = net.init_hidden(n, device) if net.is_rnn else None
        for _ in range(360):
            active = seat >= 0
            if not active.any():
                break
            act_rows = np.where(active)[0]
            obs_t = torch.as_tensor(obs[act_rows], device=device).unsqueeze(0)
            if h is not None:
                idx_t = torch.as_tensor(act_rows, device=device, dtype=torch.long)
                h_in = h.index_select(1, idx_t)
            else:
                h_in = None
            # Strict zero-privilege execution: priv=None!
            out_t = net(obs_t, None, h_in)
            logits, h_out = out_t[0], out_t[2]
            a_np = logits[0].argmax(dim=-1).cpu().numpy().astype(np.int32)
            if h is not None:
                h.index_copy_(1, idx_t, h_out)
            full_act = np.zeros(n, dtype=np.int32)
            full_act[act_rows] = a_np
            obs, _, seat, _, _, done = world.step(full_act)
            if done.all():
                break
        assert done.all()
        x, _, _ = world.results()
        ego_scores_g.append(x[:, :, 0].sum(axis=1, dtype=np.float64))
        mate_scores_g.append(x[:, :, 1:4].sum(axis=1, dtype=np.float64).mean(axis=1))
        wins_g.append(x[:, :, 4].sum(axis=1, dtype=np.float64))
        aid_g.append(x[:, :, 7].sum(axis=1, dtype=np.float64))
        big_g.append(x[:, :, 8].sum(axis=1, dtype=np.float64))
        gift_g.append(x[:, :, 10].sum(axis=1, dtype=np.float64))

    return {
        "ego": np.mean(ego_scores_g, axis=0),     # (n,) per-key average over 3 groups
        "mate": np.mean(mate_scores_g, axis=0),
        "wins": np.mean(wins_g, axis=0),
        "aid": np.mean(aid_g, axis=0),
        "big": np.mean(big_g, axis=0),
        "gifts": np.mean(gift_g, axis=0),
    }


@torch.inference_mode()
def eval_four_seat_nets(nets_rel4, first_key: int, n: int, device: torch.device):
    """
    Evaluate 4 neural policies simultaneously in 4-seat full control.
    nets_rel4: list of 4 models indexed by relative seat r = (phys_seat - ego) % 4.
      - r == 0 is the focal seat (ego = row % 4)
      - r == 1, 2, 3 are the 3 teammates
    If all 4 entries are the same object, uses a single batched forward pass for speed!
    """
    world = env_ma.WorldMA(n)
    obs, _, seat, _ = world.reset(first_key, ctrl_mask=15, npc_type=0, group=0)
    ego_arr = (np.arange(n, dtype=np.int32) % 4)

    same_net = all(m is nets_rel4[0] for m in nets_rel4[1:])
    if same_net:
        net = nets_rel4[0]
        h_pool = net.init_hidden(4 * n, device).squeeze(0) if net.is_rnn else None
        for _ in range(1200):
            active = seat >= 0
            if not active.any():
                break
            act_rows = np.where(active)[0]
            act_slots = 4 * act_rows + seat[act_rows]
            obs_t = torch.as_tensor(obs[act_rows], device=device).unsqueeze(0)
            if h_pool is not None:
                idx_t = torch.as_tensor(act_slots, device=device, dtype=torch.long)
                h_in = h_pool.index_select(0, idx_t).unsqueeze(0)
            else:
                h_in = None
            out_t = net(obs_t, None, h_in)
            logits, h_out = out_t[0], out_t[2]
            a_np = logits[0].argmax(dim=-1).cpu().numpy().astype(np.int32)
            if h_pool is not None:
                h_pool.index_copy_(0, idx_t, h_out.squeeze(0))
            full_act = np.zeros(n, dtype=np.int32)
            full_act[act_rows] = a_np
            obs, _, seat, _, _, done = world.step(full_act)
            if done.all():
                break
    else:
        # 4 separate networks (one per relative seat r in 0..3)
        h_pools = [
            m.init_hidden(n, device).squeeze(0) if m.is_rnn else None
            for m in nets_rel4
        ]
        for _ in range(1200):
            active = seat >= 0
            if not active.any():
                break
            full_act = np.zeros(n, dtype=np.int32)
            rel_seat = (seat - ego_arr) % 4
            for r in range(4):
                rows_r = np.where(active & (rel_seat == r))[0]
                if len(rows_r) == 0:
                    continue
                m = nets_rel4[r]
                obs_t = torch.as_tensor(obs[rows_r], device=device).unsqueeze(0)
                if h_pools[r] is not None:
                    idx_t = torch.as_tensor(rows_r, device=device, dtype=torch.long)
                    h_in = h_pools[r].index_select(0, idx_t).unsqueeze(0)
                else:
                    h_in = None
                out_t = m(obs_t, None, h_in)
                logits, h_out = out_t[0], out_t[2]
                a_np = logits[0].argmax(dim=-1).cpu().numpy().astype(np.int32)
                if h_pools[r] is not None:
                    h_pools[r].index_copy_(0, idx_t, h_out.squeeze(0))
                full_act[rows_r] = a_np
            obs, _, seat, _, _, done = world.step(full_act)
            if done.all():
                break

    assert done.all()
    x, phys, _ = world.results()
    return {
        "ego": x[:, :, 0].sum(axis=1, dtype=np.float64),
        "team": phys.sum(axis=1, dtype=np.float64).mean(axis=1),
        "mate": x[:, :, 1:4].sum(axis=1, dtype=np.float64).mean(axis=1),
        "wins": x[:, :, 4].sum(axis=1, dtype=np.float64),
        "aid": x[:, :, 7].sum(axis=1, dtype=np.float64),
        "big": x[:, :, 8].sum(axis=1, dtype=np.float64),
        "gifts": x[:, :, 10].sum(axis=1, dtype=np.float64),
    }


def eval_basic_reference(n: int = 2048):
    """Reference basic heuristic across the same keys."""
    out = {}
    # 4-seat basic
    w = env_ma.WorldMA(n)
    obs, _, seat, _ = w.reset(1390000000, ctrl_mask=15)
    for _ in range(1200):
        obs, _, seat, _, _, done = w.step(obs[:, 16:32].argmax(1).astype(np.int32))
        if done.all(): break
    x, phys, _ = w.results()
    out["team_4seat"] = {"ego": float(x[:,:,0].sum(1).mean()), "wins": float(x[:,:,4].sum(1).mean())}
    for tag, key, tr in [
        ("prog_v73", 1356000000, False), ("prog_new", 1392000000, False),
        ("cem_v73", 1357000000, True), ("cem_new", 1394000000, True),
    ]:
        egos, wins = [], []
        for g in range(3):
            obs, _, seat, _ = w.reset_single(key, group=g, transfer=tr)
            for _ in range(360):
                obs, _, seat, _, _, done = w.step(obs[:, 16:32].argmax(1).astype(np.int32))
                if done.all(): break
            x, _, _ = w.results()
            egos.append(x[:,:,0].sum(1).mean())
            wins.append(x[:,:,4].sum(1).mean())
        out[tag] = {"ego": float(np.mean(egos)), "wins": float(np.mean(wins))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="runs/main")
    ap.add_argument("--step", type=int, default=300)
    ap.add_argument("--arms", nargs="+", default=["ippo","rippo","mappo","mappo_mix","dhpb_4seat","dhpb_mix","dhpb_nobelief","dhpb_nodual"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out_json", default="eval_summary.json")
    args = ap.parse_args()

    env_ma.set_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(__file__).resolve().parents[1] / args.run_dir
    wdir = run_dir / "weights"

    # Load all available models
    models = {}
    for arm in args.arms:
        models[arm] = {}
        for s in args.seeds:
            p = wdir / f"{arm}-s{s}-step{args.step}.pt"
            if p.exists():
                models[arm][s] = load_net(arm, p, device)

    results = {"step": args.step, "n": args.n, "basic_ref": eval_basic_reference(args.n), "arms": {}}
    per_key_dump = {}

    has_xalgo = all(len(models.get(a, {})) > 0 for a in ("ippo", "rippo", "mappo"))

    for arm in args.arms:
        avail = sorted(models[arm].keys())
        if not avail:
            continue
        t0 = time.monotonic()
        arm_res = {k: [] for k in ("team_4seat", "adhoc_xseed", "adhoc_xalgo", "prog_v73", "prog_new", "cem_v73", "cem_new")}
        for s in avail:
            net = models[arm][s]
            arm_res["team_4seat"].append(eval_four_seat_nets([net, net, net, net], 1390000000, args.n, device))
            if len(avail) >= 4:
                others = [models[arm][avail[(avail.index(s) + o) % len(avail)]] for o in (1, 2, 3)]
                arm_res["adhoc_xseed"].append(eval_four_seat_nets([net, *others], 1390000000, args.n, device))
            if has_xalgo:
                os_idx = (s + 1) % len(models["ippo"])
                p_ippo = models["ippo"][sorted(models["ippo"].keys())[os_idx % len(models["ippo"])]]
                p_rippo = models["rippo"][sorted(models["rippo"].keys())[os_idx % len(models["rippo"])]]
                p_mappo = models["mappo"][sorted(models["mappo"].keys())[os_idx % len(models["mappo"])]]
                arm_res["adhoc_xalgo"].append(eval_four_seat_nets([net, p_ippo, p_rippo, p_mappo], 1390000000, args.n, device))
            arm_res["prog_v73"].append(eval_single_seat(net, 1356000000, args.n, False, device))
            arm_res["prog_new"].append(eval_single_seat(net, 1392000000, args.n, False, device))
            arm_res["cem_v73"].append(eval_single_seat(net, 1357000000, args.n, True, device))
            arm_res["cem_new"].append(eval_single_seat(net, 1394000000, args.n, True, device))

        summary = {"seeds": avail}
        per_key_dump[arm] = {}
        for k, lst in arm_res.items():
            if not lst:
                continue
            ego_mat = np.stack([d["ego"] for d in lst], axis=0)   # (S, n)
            mate_mat = np.stack([d["mate"] for d in lst], axis=0)
            wins_mat = np.stack([d["wins"] for d in lst], axis=0)
            aid_mat = np.stack([d["aid"] for d in lst], axis=0)
            big_mat = np.stack([d["big"] for d in lst], axis=0)
            gift_mat = np.stack([d["gifts"] for d in lst], axis=0)
            ego_key = ego_mat.mean(axis=0)
            per_key_dump[arm][k] = ego_key
            summary[k] = {
                "ego_mean": float(ego_key.mean()),
                "ego_se": float(ego_key.std(ddof=1) / np.sqrt(args.n)),
                "ego_seeds": [round(float(v), 4) for v in ego_mat.mean(axis=1)],
                "mate_mean": float(mate_mat.mean()),
                "wins_mean": float(wins_mat.mean()),
                "aid_mean": float(aid_mat.mean()),
                "big_mean": float(big_mat.mean()),
                "gifts_mean": float(gift_mat.mean()),
            }
        results["arms"][arm] = summary
        print(
            f"[EVAL {arm:13s} ({len(avail)} seeds, {time.monotonic()-t0:.1f}s)] "
            f"4s={summary['team_4seat']['ego_mean']:.4f}(w={summary['team_4seat']['wins_mean']:.2f}) | "
            f"xseed={summary.get('adhoc_xseed',{}).get('ego_mean',0):.4f} | "
            f"xalgo={summary.get('adhoc_xalgo',{}).get('ego_mean',0):.4f} | "
            f"prog73={summary['prog_v73']['ego_mean']:.4f} | "
            f"cem73={summary['cem_v73']['ego_mean']:.4f}",
            flush=True,
        )

    out_path = run_dir / args.out_json
    out_path.write_text(json.dumps(results, indent=2))
    np.savez_compressed(
        run_dir / (Path(args.out_json).stem + "_perkey.npz"),
        **{f"{a}__{k}": v for a, d in per_key_dump.items() for k, v in d.items()}
    )
    print(f"SAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()
