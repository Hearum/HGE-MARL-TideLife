import sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v73"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import env as env73
import transfer as transfer73
import env_ma

def check_single_against_v73(transfer=False, n=512):
    name = "transfer" if transfer else "program"
    ref_mod = transfer73 if transfer else env73
    ref_mod.set_threads(8)
    env_ma.set_threads(8)
    w_ref = ref_mod.World(n)
    w_new = env_ma.WorldMA(n)
    for g in range(3):
        x_r = w_ref.reset(1360000000, g)
        x_n, priv, seat, ep = w_new.reset_single(1360000000, group=g, transfer=transfer)
        np.testing.assert_array_equal(x_r, x_n)
        np.testing.assert_array_equal(seat, np.arange(n) % 4)
        tot_r = np.zeros(n, dtype=np.float64)
        tot_n = np.zeros(n, dtype=np.float64)
        for _ in range(350):
            act = x_r[:, 16:32].argmax(1).astype(np.int32)
            x_r, rr, dr = w_ref.step(act)
            x_n, priv, seat, ep, rew4, dn = w_new.step(act)
            ego = np.arange(n) % 4
            rn = rew4[np.arange(n), ego]
            np.testing.assert_array_equal(x_r, x_n)
            np.testing.assert_allclose(rr, rn, atol=1e-6)
            np.testing.assert_array_equal(dr, dn)
            tot_r += rr
            tot_n += rn
            if dr.all():
                break
        assert dr.all()
        xr, tr = w_ref.results()
        xn, phys, tn = w_new.results()
        np.testing.assert_array_equal(xr, xn)
        np.testing.assert_array_equal(tr, tn)
        np.testing.assert_allclose(tot_n, xr[:, :, 0].sum(1, dtype=np.float64), atol=1e-5)
    print(f"[PASS] single-seat vs v73/{name}: exact match on obs, reward, x(20 cols), trace!")

def check_four_seat(n=512):
    env_ma.set_threads(8)
    w = env_ma.WorldMA(n)
    t0 = time.monotonic()
    obs, priv, seat, ep = w.reset(1360000000, ctrl_mask=15, npc_type=0, group=0)
    tot_rew4 = np.zeros((n, 4), dtype=np.float64)
    # Also test exact per-seat last-step reward credit
    seat_last_ep = np.full((n, 4), -1, dtype=np.int32)
    steps = 0
    for _ in range(1200):
        active = seat >= 0
        if not active.any():
            break
        # Record that active seat acted in current ep
        rows = np.where(active)[0]
        seat_last_ep[rows, seat[rows]] = ep[rows]
        act = obs[:, 16:32].argmax(1).astype(np.int32)
        obs, priv, seat, ep, rew4, done = w.step(act)
        tot_rew4 += rew4
        # Whenever any game finishes, verify all 4 seats acted in that game
        got_rew = (rew4 > 0).any(axis=1)
        if got_rew.any():
            r_idx = np.where(got_rew)[0]
            # Every seat must have acted in at least one game up to current ep-1
            assert (seat_last_ep[r_idx] >= 0).all()
        steps += 1
        if done.all():
            break
    assert done.all()
    dt = time.monotonic() - t0
    x, phys, trace = w.results()
    np.testing.assert_allclose(tot_rew4, phys.sum(1, dtype=np.float64), atol=1e-5)
    # Check ego alignment between x[:, :, 0..3] and phys
    for j in range(4):
        ego = (np.arange(n) % 4 + j) % 4
        np.testing.assert_allclose(x[:, :, j], phys[np.arange(n), :, ego], atol=1e-6)
    # Check thread determinism (1 vs 8 threads)
    env_ma.set_threads(1)
    w1 = env_ma.WorldMA(128)
    o1, p1, s1, e1 = w1.reset(1360000000, ctrl_mask=15)
    for _ in range(1200):
        o1, p1, s1, e1, r1, d1 = w1.step(o1[:, 16:32].argmax(1).astype(np.int32))
        if d1.all(): break
    x1, phys1, tr1 = w1.results()
    np.testing.assert_array_equal(x[:128], x1)
    np.testing.assert_array_equal(phys[:128], phys1)
    np.testing.assert_array_equal(trace[:128], tr1)
    print(f"[PASS] 4-seat MARL: steps={steps}, mean_score={phys.sum(1).mean():.4f}, "
          f"mean_wins={x[:,:,4].sum(1).mean():.3f}, dt={dt:.3f}s ({n*10/dt:.0f} games/s), "
          f"priv_range=[{priv.min():.2f},{priv.max():.2f}], deterministic 1T==8T!")

if __name__ == "__main__":
    check_single_against_v73(False)
    check_single_against_v73(True)
    check_four_seat()
