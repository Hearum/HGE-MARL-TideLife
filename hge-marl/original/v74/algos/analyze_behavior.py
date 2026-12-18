"""
Deep scientific analysis for Tidewatch V74:
  1. Paired bootstrap/normal 95% CI & relative gain tables across all benchmarks.
  2. Online Partner-Belief Probing (zero-privilege execution!): measures how accurately
     EB-MARL's belief_head decodes unseen teammates' hidden 10-game deck build,
     private preference weights, and cooperation tendency across games 1 -> 10.
  3. Selective assistance & tactical behavior breakdown (rescue rate, risky aid, gift rate).
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import env_ma
from algos.models_v2 import build_model_v2

torch.set_num_threads(1)


@torch.inference_mode()
def probe_belief_accuracy(arm: str, ckpt_path: Path, first_key: int, n: int, transfer: bool, device: torch.device):
    net = build_model_v2(arm).to(device)
    data = torch.load(ckpt_path, map_location=device, weights_only=True)
    net.load_state_dict(data["state_dict"])
    net.eval()

    world = env_ma.WorldMA(n)
    # Accumulate per-episode (0..9) decoding accuracy across all 3 groups
    build_correct = np.zeros(10, dtype=np.float64)
    build_total = np.zeros(10, dtype=np.float64)
    pref_top1 = np.zeros(10, dtype=np.float64)
    pref_mae = np.zeros(10, dtype=np.float64)
    slow_correct = np.zeros(10, dtype=np.float64)
    coop_preds = [[] for _ in range(10)]
    coop_tgts = [[] for _ in range(10)]

    for g in range(3):
        obs, priv, seat, ep = world.reset_single(first_key, group=g, transfer=transfer)
        h = net.init_hidden(n, device)
        for _ in range(360):
            active = seat >= 0
            if not active.any():
                break
            act_rows = np.where(active)[0]
            ep_now = ep[act_rows]
            obs_t = torch.as_tensor(obs[act_rows], device=device).unsqueeze(0)
            priv_t = torch.as_tensor(priv[act_rows], device=device).unsqueeze(0)
            idx_t = torch.as_tensor(act_rows, device=device, dtype=torch.long)
            h_in = h.index_select(1, idx_t)

            # Note: belief_logits inside CEBMARL depends ONLY on obs & h_in (never priv)!
            # We pass priv_t only so forward returns belief_logits alongside logits.
            logits, _, h_out, belief_logits, _, _ = net(obs_t, priv_t, h_in)
            h.index_copy_(1, idx_t, h_out)
            a_np = logits[0].argmax(dim=-1).cpu().numpy().astype(np.int32)

            if belief_logits is not None:
                bl = belief_logits[0]  # (K, 3, 10)
                p_pred = F.softmax(bl[..., 0:4], dim=-1).cpu().numpy()
                slow_p = torch.sigmoid(bl[..., 4]).cpu().numpy()
                build_p = torch.sigmoid(bl[..., 5]).cpu().numpy()
                coop_p = torch.sigmoid(bl[..., 9]).cpu().numpy()

                p_priv = priv[act_rows, 14:56].reshape(-1, 3, 14)
                p_tgt = p_priv[..., 0:4]
                slow_t = p_priv[..., 4]
                build_t = p_priv[..., 5]
                coop_t = p_priv[..., 13]

                for e_idx in np.unique(ep_now):
                    m = ep_now == e_idx
                    cnt = m.sum() * 3
                    build_correct[e_idx] += ((build_p[m] > 0.5) == (build_t[m] > 0.5)).sum()
                    slow_correct[e_idx] += ((slow_p[m] > 0.5) == (slow_t[m] > 0.5)).sum()
                    # Top-1 preference accuracy (among non-uniform prefs where max > 0.3)
                    non_u = p_tgt[m].max(axis=-1) > 0.30
                    if non_u.any():
                        pref_top1[e_idx] += (p_pred[m][non_u].argmax(-1) == p_tgt[m][non_u].argmax(-1)).sum()
                    pref_mae[e_idx] += np.abs(p_pred[m] - p_tgt[m]).mean(axis=-1).sum()
                    build_total[e_idx] += cnt
                    if not transfer:
                        coop_preds[e_idx].append(coop_p[m].reshape(-1))
                        coop_tgts[e_idx].append(coop_t[m].reshape(-1))

            full_act = np.zeros(n, dtype=np.int32)
            full_act[act_rows] = a_np
            obs, priv, seat, ep, _, done = world.step(full_act)
            if done.all():
                break
        assert done.all()

    out = []
    for e in range(10):
        corr = 0.0
        if coop_preds[e]:
            cp = np.concatenate(coop_preds[e])
            ct = np.concatenate(coop_tgts[e])
            if cp.std() > 1e-6 and ct.std() > 1e-6:
                corr = float(np.corrcoef(cp, ct)[0, 1])
        out.append({
            "game": e + 1,
            "build_acc": round(float(build_correct[e] / max(1, build_total[e])), 4),
            "slow_acc": round(float(slow_correct[e] / max(1, build_total[e])), 4),
            "pref_mae": round(float(pref_mae[e] / max(1, build_total[e])), 4),
            "coop_corr": round(corr, 4),
        })
    return out


def paired_ci(a: np.ndarray, b: np.ndarray, mult: float = 1.96):
    diff = a - b
    mean_d = float(diff.mean())
    se_d = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    rel = mean_d / float(b.mean()) * 100.0
    return {
        "a": round(float(a.mean()), 4),
        "b": round(float(b.mean()), 4),
        "diff": round(mean_d, 4),
        "ci95": [round(mean_d - mult * se_d, 4), round(mean_d + mult * se_d, 4)],
        "rel_pct": round(rel, 2),
        "z": round(mean_d / (se_d + 1e-12), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="ebmarl_single")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    env_ma.set_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_prog = probe_belief_accuracy(args.arm, Path(args.ckpt), 1392000000, args.n, False, device)
    res_cem = probe_belief_accuracy(args.arm, Path(args.ckpt), 1394000000, args.n, True, device)
    print(f"\n=== Online Partner Belief Decoding ({args.arm}, zero-privilege execution) ===")
    print("Program teammates (new key 1392000000):")
    for r in res_prog:
        print(f"  Game {r['game']:2d}: build_acc={r['build_acc']*100:5.2f}% | slow_acc={r['slow_acc']*100:5.2f}% | pref_mae={r['pref_mae']:.4f} | coop_r={r['coop_corr']:+.4f}")
    print("Zero-Shot Unseen Frozen V72 CEM teammates (new key 1394000000):")
    for r in res_cem:
        print(f"  Game {r['game']:2d}: build_acc={r['build_acc']*100:5.2f}% | slow_acc={r['slow_acc']*100:5.2f}% | pref_mae={r['pref_mae']:.4f}")


if __name__ == "__main__":
    main()
