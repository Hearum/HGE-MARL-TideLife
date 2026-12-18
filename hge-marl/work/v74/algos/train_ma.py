import os, sys, time, json, math, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import env_ma
from algos.models import build_model

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

MIXED_ARMS = {"mappo_mix", "dhpb_mix", "dhpb_nobelief", "dhpb_nodual"}
SEEDS = [103, 211, 307, 419, 523]


def make_batch_config(arm: str, step_idx: int, rng: np.random.Generator):
    """
    Ensure EXACTLY M = 1024 controlled 10-game agent trajectories per batch for ALL arms:
      - Pure 4-seat arms: n = 256 worlds, all ctrl_mask = 15 -> 256 * 4 = 1024 trajectories
      - Mixed arms:       n = 384 worlds:
          * 192 worlds of 4-seat co-play (ctrl_mask = 15)               -> 768 trajectories
          *  64 worlds of 2-seat + 2 program NPCs (random 2 bits set)   -> 128 trajectories
          * 128 worlds of 1-seat + 3 program NPCs (ctrl_mask = 1<<ego)  -> 128 trajectories
          Total = 768 + 128 + 128 = 1024 controlled trajectories!
    Zero V72 CEM weights are ever touched during training (strict zero-shot transfer!).
    """
    if arm not in MIXED_ARMS:
        n = 256
        cm = np.full(n, 15, dtype=np.int32)
        nt = np.zeros(n, dtype=np.int32)
        gp = np.zeros(n, dtype=np.int32)
        return n, cm, nt, gp

    n = 384
    cm = np.zeros(n, dtype=np.int32)
    nt = np.zeros(n, dtype=np.int32)
    gp = np.zeros(n, dtype=np.int32)

    # 0..191: 4-seat co-play
    cm[:192] = 15
    # 192..255: 2-seat co-play + 2 program teammates (varied groups 0,1,2)
    pairs = np.array([3, 5, 6, 9, 10, 12], dtype=np.int32)
    cm[192:256] = pairs[rng.integers(0, 6, size=64)]
    gp[192:256] = (np.arange(64) + step_idx) % 3
    # 256..383: 1-seat + 3 program teammates (varied groups 0,1,2)
    egos = (np.arange(256, 384) % 4).astype(np.int32)
    cm[256:384] = (1 << egos)
    gp[256:384] = (np.arange(128) + step_idx) % 3
    return n, cm, nt, gp


def compute_advantages(ep_arr, rew_arr, val_arr, live_arr, dual: bool):
    """
    ep_arr:   (T, M) int32
    rew_arr:  (T, M) float32
    val_arr:  (T, M, 2) float32
    live_arr: (T, M) bool
    """
    T, M = live_arr.shape
    ga = np.zeros((T, M, 2), dtype=np.float32)
    nextval = np.zeros((M, 2), dtype=np.float32)
    nextep = np.full((M,), -1, dtype=np.int32)
    carry = np.zeros((M, 2), dtype=np.float32)

    for k in range(T - 1, -1, -1):
        live = live_arr[k]
        ep = ep_arr[k]
        if dual:
            same = (ep == nextep).astype(np.float32)
            diff = 1.0 - same
            u = rew_arr[k] + same * nextval[:, 0] - val_arr[k, :, 0] + 0.98 * same * carry[:, 0]
            v = nextval[:, 1] + diff * nextval[:, 0] - val_arr[k, :, 1] + 0.80 * (carry[:, 1] + diff * carry[:, 0])
            carry[:, 0] = u
            carry[:, 1] = v
        else:
            carry[:, 0] = rew_arr[k] + nextval[:, 0] - val_arr[k, :, 0] + 0.95 * carry[:, 0]
            carry[:, 1] = 0.0
        carry[~live] = 0.0
        ga[k] = carry
        nextval = val_arr[k] * live[:, None]
        nextep = np.where(live, ep, -1)

    adv_raw = ga.sum(axis=2)
    active = adv_raw[live_arr]
    adv_norm = (adv_raw - active.mean()) / (active.std() + 1e-6)
    ret = ga + val_arr
    return adv_norm.astype(np.float32), ret.astype(np.float32)


@torch.inference_mode()
def collect_rollout(net, world, first_key: int, cm, nt, gp, device: torch.device):
    n = world.n
    obs, priv, seat, ep = world.reset(first_key, ctrl_mask=cm, npc_type=nt, group=gp)

    # Pre-allocate compact per-seat trajectory buffers (T_CAP = 260 covers 10 games easily)
    T_CAP = 260
    S = 4 * n
    obs_buf = np.zeros((T_CAP, S, 192), dtype=np.float32)
    priv_buf = np.zeros((T_CAP, S, 56), dtype=np.float32)
    act_buf = np.zeros((T_CAP, S), dtype=np.int64)
    logp_buf = np.zeros((T_CAP, S), dtype=np.float32)
    val_buf = np.zeros((T_CAP, S, 2), dtype=np.float32)
    rew_buf = np.zeros((T_CAP, S), dtype=np.float32)
    ep_buf = np.zeros((T_CAP, S), dtype=np.int32)
    live_buf = np.zeros((T_CAP, S), dtype=bool)
    step_ptr = np.zeros((n, 4), dtype=np.int32)

    h_pool = None
    if net.is_rnn:
        h0 = net.init_hidden(S, device)  # (1, 4n, H_total)
        h_pool = h0.squeeze(0)           # (4n, H_total)

    ar_n = np.arange(n, dtype=np.int32)
    for _ in range(1200):
        active = seat >= 0
        if not active.any():
            break
        act_rows = np.where(active)[0]
        act_seats = seat[act_rows]
        act_slots = 4 * act_rows + act_seats

        obs_t = torch.as_tensor(obs[act_rows], device=device).unsqueeze(0)   # (1, K, 192)
        priv_t = torch.as_tensor(priv[act_rows], device=device).unsqueeze(0) # (1, K, 56)
        if h_pool is not None:
            slot_idx_t = torch.as_tensor(act_slots, device=device, dtype=torch.long)
            h_in = h_pool.index_select(0, slot_idx_t).unsqueeze(0)           # (1, K, H_total)
        else:
            h_in = None

        logits, v, h_out, _ = net(obs_t, priv_t, h_in)
        lp = F.log_softmax(logits[0], dim=-1)
        # Gumbel-max categorical sampling
        gumbel = -torch.empty_like(lp).exponential_().log()
        a_t = (lp + gumbel).argmax(dim=-1)
        a_lp = lp.gather(1, a_t.unsqueeze(1)).squeeze(1)

        if h_pool is not None:
            h_pool.index_copy_(0, slot_idx_t, h_out.squeeze(0))

        a_np = a_t.cpu().numpy()
        lp_np = a_lp.cpu().numpy()
        v_np = v[0].cpu().numpy()

        ptrs = step_ptr[act_rows, act_seats]
        if ptrs.max() >= T_CAP:
            raise RuntimeError(f"T_CAP={T_CAP} exceeded: {ptrs.max()}")

        obs_buf[ptrs, act_slots] = obs[act_rows]
        priv_buf[ptrs, act_slots] = priv[act_rows]
        act_buf[ptrs, act_slots] = a_np
        logp_buf[ptrs, act_slots] = lp_np
        val_buf[ptrs, act_slots] = v_np
        ep_buf[ptrs, act_slots] = ep[act_rows]
        live_buf[ptrs, act_slots] = True
        step_ptr[act_rows, act_seats] = ptrs + 1

        full_act = np.zeros(n, dtype=np.int32)
        full_act[act_rows] = a_np.astype(np.int32)
        obs, priv, seat, ep, rew4, done = world.step(full_act)

        # Assign finished-game rewards to the last decision step of each controlled seat
        nz_r, nz_s = np.where((rew4 != 0.0) & (step_ptr > 0))
        if len(nz_r) > 0:
            nz_slots = 4 * nz_r + nz_s
            nz_ptrs = step_ptr[nz_r, nz_s] - 1
            rew_buf[nz_ptrs, nz_slots] += rew4[nz_r, nz_s]

        if done.all():
            break

    assert done.all(), "Episode did not finish within step limit"
    x_res, phys_scores, _ = world.results()

    # Select only controlled trajectories (step_ptr > 0)
    flat_ptr = step_ptr.reshape(-1)
    kept_slots = np.where(flat_ptr > 0)[0]
    T_max = int(flat_ptr[kept_slots].max())

    obs_k = obs_buf[:T_max, kept_slots]
    priv_k = priv_buf[:T_max, kept_slots]
    act_k = act_buf[:T_max, kept_slots]
    logp_k = logp_buf[:T_max, kept_slots]
    val_k = val_buf[:T_max, kept_slots]
    rew_k = rew_buf[:T_max, kept_slots]
    ep_k = ep_buf[:T_max, kept_slots]
    live_k = live_buf[:T_max, kept_slots]

    # Strict reward conservation check against C++ results()
    env_idx = kept_slots // 4
    seat_idx = kept_slots % 4
    expected_tot = phys_scores[env_idx, :, seat_idx].sum(axis=1, dtype=np.float64)
    recorded_tot = rew_k.sum(axis=0, dtype=np.float64)
    max_err = float(np.max(np.abs(expected_tot - recorded_tot)))
    if max_err > 1e-4:
        raise AssertionError(f"Reward conservation mismatch: max_err={max_err}")

    adv_k, ret_k = compute_advantages(ep_k, rew_k, val_k, live_k, net.dual)

    batch = (
        torch.as_tensor(obs_k, device=device),
        torch.as_tensor(priv_k, device=device),
        torch.as_tensor(act_k, device=device),
        torch.as_tensor(logp_k, device=device),
        torch.as_tensor(live_k, device=device),
        torch.as_tensor(adv_k, device=device),
        torch.as_tensor(ret_k, device=device),
    )

    # Summary stats split by 4-seat vs single-seat if mixed
    is_4seat = cm[env_idx] == 15
    mean_4s = float(expected_tot[is_4seat].mean()) if is_4seat.any() else 0.0
    is_1seat = np.isin(cm[env_idx], [1, 2, 4, 8])
    mean_1s = float(expected_tot[is_1seat].mean()) if is_1seat.any() else 0.0
    wins_all = float(x_res[:, :, 4].sum(1).mean())
    metrics = {
        "mean_ret": float(expected_tot.mean()),
        "mean_4s": mean_4s,
        "mean_1s": mean_1s,
        "mean_wins": wins_all,
        "active_steps": int(live_k.sum()),
        "M": int(len(kept_slots)),
        "T_max": T_max,
    }
    return batch, metrics


def ppo_update(net, opt, batch, epochs: int, mb_size: int, ent_coef: float, belief_coef: float):
    obs_b, priv_b, act_b, old_lp_b, live_b, adv_b, ret_b = batch
    M = obs_b.shape[1]
    device = obs_b.device
    stats = []

    for _ in range(epochs):
        perm = torch.randperm(M, device=device)
        for idx in perm.split(mb_size):
            x = obs_b.index_select(1, idx)
            pr = priv_b.index_select(1, idx)
            a = act_b.index_select(1, idx)
            old_lp = old_lp_b.index_select(1, idx)
            mask = live_b.index_select(1, idx).float()
            adv = adv_b.index_select(1, idx)
            ret = ret_b.index_select(1, idx)

            logits, v, _, belief_pred = net(x, pr, None)
            lp = F.log_softmax(logits, dim=-1)
            new_lp = lp.gather(-1, a.unsqueeze(-1)).squeeze(-1)
            delta = new_lp - old_lp
            ratio = delta.exp()

            surr1 = ratio * adv
            surr2 = ratio.clamp(0.8, 1.2) * adv
            policy_loss = -torch.minimum(surr1, surr2)

            probs = lp.exp()
            entropy = -(probs * lp.clamp(min=-100.0)).sum(dim=-1)
            value_loss = ((v - ret) ** 2).sum(dim=-1)

            den = mask.sum().clamp(min=1.0)
            p_l = (policy_loss * mask).sum() / den
            v_l = (value_loss * mask).sum() / den
            e_l = (entropy * mask).sum() / den

            b_l = torch.zeros((), device=device)
            if belief_pred is not None and belief_coef > 0.0:
                # Targets: 3 teammates in priv[..., 14:56] -> (T, B, 3, 14)
                T, B = x.shape[0], x.shape[1]
                p_priv = pr[..., 14:56].reshape(T, B, 3, 14)
                pref_tgt = p_priv[..., 0:4]        # simplex weights summing to 1
                bin_tgt = p_priv[..., 4:9]         # [slow, build, deal0, deal1, deal2]

                pref_logp = F.log_softmax(belief_pred[..., 0:4], dim=-1)
                pref_ce = -(pref_tgt * pref_logp).sum(dim=-1).mean(dim=-1)  # (T, B)
                bin_bce = F.binary_cross_entropy_with_logits(
                    belief_pred[..., 4:9], bin_tgt, reduction="none"
                ).mean(dim=(-1, -2))  # (T, B)
                b_l = ((pref_ce + bin_bce) * mask).sum() / den

            loss = p_l + 0.25 * v_l - ent_coef * e_l + belief_coef * b_l

            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0 - delta) * mask).sum() / den
                stats.append(torch.stack([loss.detach(), p_l.detach(), v_l.detach(), e_l.detach(), b_l.detach(), approx_kl, gnorm]))

    return torch.stack(stats).mean(0).cpu().numpy()


def train_arm(arm: str, seed_idx: int, steps: int, out_dir: Path, threads: int, smoke: bool = False):
    env_ma.set_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = SEEDS[seed_idx]
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 99991)

    net = build_model(arm).to(device)
    lr_max = 1.5e-3
    lr_min = 1.5e-4
    opt = torch.optim.AdamW(net.parameters(), lr=lr_max, eps=1e-5, weight_decay=1e-4)

    n_init, _, _, _ = make_batch_config(arm, 0, rng)
    world = env_ma.WorldMA(n_init)

    save_dir = out_dir / "weights"
    save_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"train_{arm}_s{seed_idx}.jsonl"

    t_start = time.monotonic()
    total_active_steps = 0
    total_steps = 3 if smoke else steps
    base_key = 1360000000 if smoke else (1370000000 + 2000000 * seed_idx)
    belief_coef = 0.25 if net.use_belief else 0.0

    with open(log_path, "w") as lf:
        for k in range(total_steps):
            frac = k / max(1, total_steps - 1)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))
            ent_coef = 0.015 * (1.0 - frac) + 0.002 * frac
            for pg in opt.param_groups:
                pg["lr"] = lr

            n_b, cm, nt, gp = make_batch_config(arm, k, rng)
            key = base_key + k * n_b
            t0 = time.monotonic()
            batch, metrics = collect_rollout(net, world, key, cm, nt, gp, device)
            t_roll = time.monotonic() - t0

            t1 = time.monotonic()
            stat = ppo_update(net, opt, batch, epochs=3, mb_size=128, ent_coef=ent_coef, belief_coef=belief_coef)
            t_opt = time.monotonic() - t1

            if not np.isfinite(stat).all():
                raise RuntimeError(f"Non-finite stats at step {k}: {stat}")

            total_active_steps += metrics["active_steps"]
            elapsed = time.monotonic() - t_start
            rec = {
                "arm": arm, "seed_idx": seed_idx, "step": k + 1,
                "mean_ret": round(metrics["mean_ret"], 4),
                "mean_4s": round(metrics["mean_4s"], 4),
                "mean_1s": round(metrics["mean_1s"], 4),
                "wins": round(metrics["mean_wins"], 3),
                "loss": round(float(stat[0]), 4),
                "vloss": round(float(stat[2]), 4),
                "ent": round(float(stat[3]), 4),
                "bloss": round(float(stat[4]), 4),
                "kl": round(float(stat[5]), 5),
                "gnorm": round(float(stat[6]), 3),
                "active_steps": total_active_steps,
                "t_roll": round(t_roll, 3),
                "t_opt": round(t_opt, 3),
                "elapsed": round(elapsed, 1),
            }
            lf.write(json.dumps(rec) + "\n")
            if (k + 1) % 20 == 0 or k < 3 or (k + 1) == total_steps:
                lf.flush()
                print(
                    f"[{arm:13s} s{seed_idx} {k+1:3d}/{total_steps}] "
                    f"ret={rec['mean_ret']:6.3f} (4s={rec['mean_4s']:6.3f} 1s={rec['mean_1s']:5.3f}) "
                    f"w={rec['wins']:4.2f} vl={rec['vloss']:5.3f} ent={rec['ent']:5.3f} "
                    f"bl={rec['bloss']:5.3f} kl={rec['kl']:.4f} dt={t_roll+t_opt:.2f}s ({elapsed:.0f}s)",
                    flush=True,
                )

            if (not smoke and (k + 1) in (100, 200, total_steps)) or (smoke and k + 1 == total_steps):
                ckpt = save_dir / f"{arm}-s{seed_idx}-step{k+1}.pt"
                torch.save({
                    "arm": arm,
                    "seed_idx": seed_idx,
                    "step": k + 1,
                    "active_steps": total_active_steps,
                    "elapsed": elapsed,
                    "state_dict": net.state_dict(),
                }, ckpt)

    print(f"DONE {arm} s{seed_idx}: steps={total_steps}, active_steps={total_active_steps}, elapsed={time.monotonic()-t_start:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", type=str, default="runs/main")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(__file__).resolve().parents[1] / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    for si in args.seeds:
        train_arm(args.arm, si, args.steps, out_dir, args.threads, smoke=args.smoke)


if __name__ == "__main__":
    main()
