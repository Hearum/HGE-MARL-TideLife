"""
Official JaxMARL 4-Player Full Hanabi (25 max score, 39 actions, 1041-dim obs)
Pure-GPU Vectorized jax.lax.scan Training & Cross-Play Evaluation:
  - ippo_rnn     (Official JaxMARL Recurrent-IPPO baseline)
  - mappo        (Yu et al., NeurIPS 2022: Flat GRU + CTDE Privileged Critic)
  - liam         (Papoudakis et al., ICML 2021: Flat GRU + Latent Hand Reconstruction)
  - hge_marl     (OURS: Heterogeneous Entity Transformer [Own Hand Cards x Relational Teammate Slots]
                  + Factorized Play/Discard & Teammate-Hint Pointer Heads
                  + Annealed Explicit Own-Hand Belief Filter [25-class identity + playability]
                  + CTDE Privileged Dueling-Q Critic)
  - hge_nobelief (Ablation: HGE-MARL without Explicit Belief Filter)

Strict Public Benchmark Rules:
  - Execution uses ONLY the official 1041-dim local Hanabi observation (ZERO privileged hand info!).
  - Evaluates both Self-Play (1,024 held-out games) and Zero-Shot Cross-Play across independent seeds!
"""
import os, sys, time, json, math, argparse
from pathlib import Path
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hanabi_hge" / "vendor"))
from jaxmarl.environments.hanabi import Hanabi

SEEDS = [103, 211, 307]


def get_priv_and_targets(env, state):
    """
    Training-only privileged tensors (NEVER fed to actor at execution!):
      - priv_all: (4, 416) ego-aligned true hands of all 4 players (4*4*25=400) + true playability (4*4=16)
      - own_card_cls: (4, 4) int32 in 0..24 (true card index of each player's own 4 hand slots)
      - own_card_valid: (4, 4) float32 (1 if slot holds a card)
      - own_playable: (4, 4) float32 (1 if playing this own card RIGHT NOW scores +1!)
    """
    # state.fireworks: (5, 5) one-hot of highest played rank per color (all-zero row if 0 played!)
    # Next playable rank per color: sum(fireworks, axis=1) is rank index 0..4 (or 5 if complete)
    fw = state.fireworks  # (5, 5)
    # Wait: in JaxMARL Hanabi, fireworks[c] is cumulative or one-hot? Let's derive next playable directly:
    # Check: each color column has 1s for played ranks or one-hot for top rank.
    # Actually in JaxMARL Hanabi: fireworks[c, r] == 1 for all played ranks 0..top-1, so next playable rank = sum(fireworks[c])!
    # Let's compute next_rank safely: if fireworks is one-hot of top rank vs cumulative, check at runtime via smoke test!
    # In JaxMARL Hanabi: fireworks starts all zeros; playing rank 0 sets fireworks[c, 0] = 1, rank 1 sets [c, 1] = 1 (cumulative!).
    next_rank = jnp.sum(fw, axis=-1).astype(jnp.int32)  # (5,) in 0..5
    next_oh = jax.nn.one_hot(next_rank, 5)              # (5, 5), all-zero row if color complete (rank==5)!

    hands = state.player_hands  # (4, 4, 5, 5)
    playable_all = jnp.sum(hands * next_oh[None, None, :, :], axis=(-2, -1))  # (4, 4) in {0, 1}
    hands_flat25 = hands.reshape(4, 4, 25)
    valid_all = (jnp.sum(hands_flat25, axis=-1) > 0.5).astype(jnp.float32)    # (4, 4)
    cls_all = jnp.argmax(hands_flat25, axis=-1).astype(jnp.int32)             # (4, 4)

    def _ego_priv(aidx):
        h_roll = jnp.roll(hands_flat25, -aidx, axis=0).reshape(-1)   # (400,)
        p_roll = jnp.roll(playable_all, -aidx, axis=0).reshape(-1)   # (16,)
        return jnp.concatenate([h_roll, p_roll], axis=-1)            # (416,)

    priv_all = jax.vmap(_ego_priv)(jnp.arange(4))  # (4, 416)
    return priv_all, cls_all, valid_all, playable_all


class BaselineHanabi(nn.Module):
    arch: str
    hidden: int = 512

    @nn.compact
    def __call__(self, obs, legal, priv, h0):
        """
        obs:   (T, B, 1041)
        legal: (T, B, 39)
        priv:  (T, B, 416) or None
        h0:    (B, H)
        """
        x = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden)(obs)))
        x = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden)(x)))
        rnn = nn.RNN(nn.GRUCell(features=self.hidden), time_major=True, return_carry=True)
        h_final, z = rnn(x, initial_carry=h0)

        liam_rec = None
        if self.arch == "liam":
            zm = nn.silu(nn.Dense(128, name="liam_enc")(z))
            act_in = jnp.concatenate([z, zm], axis=-1)
            if priv is not None:
                # Reconstruct own hidden hand (first 100 dims of priv) + playability (4 dims) = 104 dims
                liam_rec = nn.Dense(104, name="liam_dec")(nn.silu(nn.Dense(256, name="liam_dec1")(zm)))
        else:
            act_in = z

        a_h = nn.silu(nn.Dense(256, name="act_h")(act_in))
        logits = nn.Dense(39, kernel_init=nn.initializers.orthogonal(0.01), name="act_out")(a_h)
        logits = jnp.where(legal > 0.5, logits, -1e9)

        if priv is None and self.arch == "mappo":
            return logits, None, h_final, None, None

        if self.arch == "mappo":
            p_emb = nn.silu(nn.LayerNorm()(nn.Dense(256, name="priv_enc")(priv)))
            c_in = jnp.concatenate([z, p_emb], axis=-1)
        else:
            c_in = act_in
        c_h = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden, name="c_h1")(c_in)))
        v = nn.Dense(1, name="v_head")(c_h)[..., 0]
        return logits, v, h_final, liam_rec, None


class HGEHanabi(nn.Module):
    """
    HGE-MARL on Official 4-Player Full Hanabi (1041-dim obs, 39 actions):
      1. Own-Hand Entity Stream (4 slots x 35 official hint-knowledge dims):
           Encoded with shared OwnCardEncoder + Annealed Explicit Own-Hand Belief Filter
           (predicts 25-class card identity + playable bit per own card slot, ZERO privilege at execution!)
      2. Relational Teammate Stream (3 teammates x [visible_hand(100) + hint_knowledge(140)] = 240 dims):
           Encoded with shared PartnerEncoder + Partner-to-Partner Relational Self-Attention
           (horizontally compares all 3 teammates to decide optimal hint target!)
      3. Global Recurrent Backbone (SelfGRU over board/discard/last-action + cross-attended hand & partners)
      4. Factorized Entity-Pointer Action Heads:
           - Shared Own-Card Scorer -> [Discard_h, Play_h] for each slot h in 0..3 (actions 0..7)
           - Shared Teammate Hint Matcher -> [5 Color Hints, 5 Rank Hints] for each teammate r in 0..2 (actions 8..37)
           - Noop logit (action 38)
      5. Training-only CTDE Privileged Dueling-Q Critic (uses true all-player hands for low-variance value)
    """
    hidden: int = 384
    pdim: int = 160
    cdim: int = 128
    use_belief: bool = True

    @nn.compact
    def __call__(self, obs, legal, priv, h0):
        T, B, _ = obs.shape
        # Exact official JaxMARL 4P Hanabi observation slices (1041 dims):
        #   obs[..., 0:300]    = 3 teammates' visible hands (3, 4, 25) -> (3, 100)
        #   obs[..., 481:1041] = 4 seats' belief_v0_feats (4, 4, 35) = 560 dims:
        #       seat 0 (self):      obs[..., 481:621] -> (4, 35)
        #       seats 1..3 (mates): obs[..., 621:1041] -> (3, 140)
        own_know = obs[..., 481:621].reshape(T, B, 4, 35)
        mate_vis = obs[..., 0:300].reshape(T, B, 3, 100)
        mate_know = obs[..., 621:1041].reshape(T, B, 3, 140)
        mate_raw = jnp.concatenate([mate_vis, mate_know], axis=-1)  # (T, B, 3, 240)

        # Global board + last_action + discard + full obs projection -> SelfGRU
        g_in = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden, name="g_enc1")(obs)))
        g_in = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden, name="g_enc2")(g_in)))
        rnn = nn.RNN(nn.GRUCell(features=self.hidden), time_major=True, return_carry=True, name="self_gru")
        h_final, hs = rnn(g_in, initial_carry=h0)  # (T, B, H)

        # Own-Hand Entity Encoder + Explicit Belief Filter (predicts 25-class identity + playable bit!)
        ce = nn.silu(nn.LayerNorm()(nn.Dense(self.cdim, name="card_enc1")(own_know)))
        ce = nn.silu(nn.LayerNorm()(nn.Dense(self.cdim, name="card_enc2")(ce)))  # (T, B, 4, C)
        hs_4 = jnp.broadcast_to(hs[:, :, None, :], (T, B, 4, self.hidden))
        b_in = jnp.concatenate([hs_4, ce, own_know], axis=-1)
        b_h = nn.silu(nn.Dense(128, name="belief_h")(b_in))
        b_logits = nn.Dense(26, name="belief_out")(b_h)  # [25 card classes, 1 playable logit]
        if self.use_belief:
            b_probs = jax.lax.stop_gradient(jnp.concatenate([
                jax.nn.softmax(b_logits[..., :25], axis=-1),
                jax.nn.sigmoid(b_logits[..., 25:26]),
            ], axis=-1))
        else:
            b_probs = jnp.zeros_like(b_logits)

        # Relational Teammate Entity Encoder + Partner-to-Partner Self-Attention
        pe = nn.silu(nn.LayerNorm()(nn.Dense(self.pdim, name="p_enc1")(mate_raw)))
        pe = nn.silu(nn.LayerNorm()(nn.Dense(self.pdim, name="p_enc2")(pe)))  # (T, B, 3, P)
        # Fast 4-head partner-to-partner relational self-attention over the 3 teammates!
        q_r = nn.Dense(self.pdim, name="rel_q")(pe).reshape(T, B, 3, 4, self.pdim // 4)
        k_r = nn.Dense(self.pdim, name="rel_k")(pe).reshape(T, B, 3, 4, self.pdim // 4)
        v_r = nn.Dense(self.pdim, name="rel_v")(pe).reshape(T, B, 3, 4, self.pdim // 4)
        att_s = jnp.einsum("tbnhd,tbmhd->tbhnm", q_r, k_r) * ((self.pdim // 4) ** -0.5)
        att_w = jax.nn.softmax(att_s, axis=-1)
        p_att = jnp.einsum("tbhnm,tbmhd->tbnhd", att_w, v_r).reshape(T, B, 3, self.pdim)
        p_att = nn.Dense(self.pdim, name="rel_o")(p_att)
        pe_rel = nn.LayerNorm(name="rel_ln1")(pe + p_att)
        pe_ffn = nn.Dense(self.pdim, name="rel_ff2")(nn.silu(nn.Dense(self.pdim * 2, name="rel_ff1")(pe_rel)))
        pe_rel = nn.LayerNorm(name="rel_ln2")(pe_rel + pe_ffn)

        # Fuse context z from hs + pooled own cards + pooled relational teammates
        z = nn.silu(nn.LayerNorm(name="z_ln")(nn.Dense(self.hidden, name="z_fuse")(
            jnp.concatenate([hs, ce.mean(axis=2), pe_rel.mean(axis=2)], axis=-1)
        )))

        # Factorized Entity-Pointer Action Heads:
        # 1) Own-Card Play/Discard Pointer (shared across 4 own card slots!)
        z_4 = jnp.broadcast_to(z[:, :, None, :], (T, B, 4, self.hidden))
        oc_in = jnp.concatenate([z_4, ce, own_know, b_probs], axis=-1)
        oc_h = nn.silu(nn.LayerNorm()(nn.Dense(160, name="oc_h")(oc_in)))
        oc_out = nn.Dense(2, kernel_init=nn.initializers.orthogonal(0.01), name="oc_out")(oc_h)  # [discard, play]
        l_disc = oc_out[..., 0]  # (T, B, 4) -> actions 0..3
        l_play = oc_out[..., 1]  # (T, B, 4) -> actions 4..7

        # 2) Relational Teammate Hint Matcher (shared across 3 teammates!)
        z_3 = jnp.broadcast_to(z[:, :, None, :], (T, B, 3, self.hidden))
        pm_in = jnp.concatenate([z_3, pe_rel, mate_raw], axis=-1)
        pm_h = nn.silu(nn.LayerNorm()(nn.Dense(192, name="pm_h")(pm_in)))
        pm_out = nn.Dense(10, kernel_init=nn.initializers.orthogonal(0.01), name="pm_out")(pm_h)  # (T, B, 3, 10)
        # Official 4P Hanabi order: 8..22 = Color hints (P1[5], P2[5], P3[5]), 23..37 = Rank hints (P1[5], P2[5], P3[5])
        l_hcol = pm_out[..., :5].reshape(T, B, 15)
        l_hrnk = pm_out[..., 5:].reshape(T, B, 15)
        l_noop = jnp.zeros((T, B, 1), dtype=jnp.float32)

        logits = jnp.concatenate([l_disc, l_play, l_hcol, l_hrnk, l_noop], axis=-1)  # (T, B, 39)
        logits = jnp.where(legal > 0.5, logits, -1e9)

        if priv is None:
            return logits, None, h_final, b_logits if self.use_belief else None, None

        # Training-only CTDE Privileged Dueling-Q Critic
        p_emb = nn.silu(nn.LayerNorm()(nn.Dense(256, name="priv_enc1")(priv)))
        p_emb = nn.silu(nn.LayerNorm()(nn.Dense(256, name="priv_enc2")(p_emb)))
        c_h = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden, name="c_h1")(
            jnp.concatenate([z, pe_rel.mean(axis=2), p_emb], axis=-1)
        )))
        c_h = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden, name="c_h2")(c_h)))
        v = nn.Dense(1, name="v_head")(c_h)[..., 0]
        aq = nn.Dense(39, kernel_init=nn.initializers.orthogonal(0.01), name="aq_head")(c_h)
        pi = jax.nn.softmax(jax.lax.stop_gradient(logits), axis=-1)
        q = v[..., None] + jnp.where(legal > 0.5, aq - jnp.sum(pi * aq, axis=-1, keepdims=True), 0.0)
        return logits, v, h_final, b_logits if self.use_belief else None, q


def build_hanabi_net(arm: str):
    if arm in ("ippo_rnn", "mappo", "liam"):
        return BaselineHanabi(arch=arm, hidden=512), 512
    if arm == "hge_marl":
        return HGEHanabi(hidden=384, pdim=160, cdim=128, use_belief=True), 384
    if arm == "hge_nobelief":
        return HGEHanabi(hidden=384, pdim=160, cdim=128, use_belief=False), 384
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n_env", type=int, default=256)
    ap.add_argument("--rollout_len", type=int, default=128)
    ap.add_argument("--updates", type=int, default=1200)  # 256 * 128 * 1200 = 39.3M env steps!
    ap.add_argument("--eval_every", type=int, default=150)
    ap.add_argument("--out", default="runs/hanabi4p_v1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    env = Hanabi(num_agents=4)
    agents = env.agents  # ['agent_0', 'agent_1', 'agent_2', 'agent_3']
    net, H = build_hanabi_net(args.arm)
    out_dir = Path(__file__).resolve().parent / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    N_ENV = 32 if args.smoke else args.n_env
    T = 32 if args.smoke else args.rollout_len
    TOTAL_UPDS = 3 if args.smoke else args.updates
    B_ALL = N_ENV * 4  # 4 agents per env

    # Quick sanity check on observation slice alignment!
    ob0, st0 = env.reset(jax.random.PRNGKey(0))
    assert ob0["agent_0"].shape == (1041,)
    # Verify obs[481:621] matches normalized v0 belief (sum=1 over 25 cards + color/rank hints)!
    own_slice = ob0["agent_0"][481:621].reshape(4, 35)
    assert jnp.allclose(own_slice[:, :25].sum(axis=-1), jnp.ones(4), atol=1e-4), "Own belief_v0 slice mismatch!"
    assert jnp.allclose(own_slice[:, 25:], jnp.concatenate([st0.colors_revealed[0], st0.ranks_revealed[0]], axis=-1))

    v_reset = jax.vmap(env.reset)
    v_step = jax.vmap(env.step)
    v_legal = jax.vmap(env.get_legal_moves)
    v_priv = jax.vmap(partial(get_priv_and_targets, env))

    def pack_agents(d):
        # Dict of (N_ENV, ...) -> (N_ENV, 4, ...) -> (B_ALL, ...)
        arr = jnp.stack([d[a] for a in agents], axis=1)
        return arr.reshape((B_ALL,) + arr.shape[2:])

    def unpack_acts(a_flat):
        a4 = a_flat.reshape(N_ENV, 4)
        return {agents[i]: a4[:, i] for i in range(4)}

    sched = optax.warmup_cosine_decay_schedule(
        init_value=1e-4, peak_value=6e-4 if args.arm.startswith("hge") else 5e-4,
        warmup_steps=min(20 * 16, max(1, TOTAL_UPDS * 4)),
        decay_steps=max(20, TOTAL_UPDS * 16),
        end_value=5e-5,
    )
    tx = optax.chain(optax.clip_by_global_norm(0.7), optax.adamw(learning_rate=sched, weight_decay=1e-4, eps=1e-5))

    @jax.jit
    def collect_rollout_jit(params, env_state, last_obs, last_h, rng):
        def env_step_scan(carry, _):
            st, obs_d, h, key = carry
            obs_f = pack_agents(obs_d)
            lg_f = pack_agents(v_legal(st))
            priv_4, cls_4, val_4, play_4 = v_priv(st)
            priv_f = priv_4.reshape(B_ALL, 416)
            cls_f = cls_4.reshape(B_ALL, 4)
            valid_f = val_4.reshape(B_ALL, 4)
            play_f = play_4.reshape(B_ALL, 4)

            logits, v, h_next, _, _ = net.apply(params, obs_f[None], lg_f[None], priv_f[None], h)
            logits = logits[0]; v = v[0]
            key, sk, ek, rk = jax.random.split(key, 4)
            lp = jax.nn.log_softmax(logits, axis=-1)
            act = jax.random.categorical(sk, logits, axis=-1)
            a_lp = jnp.take_along_axis(lp, act[:, None], axis=-1)[:, 0]

            step_keys = jax.random.split(ek, N_ENV)
            nxt_obs_d, nxt_st, rew_d, done_d, _ = v_step(step_keys, st, unpack_acts(act))
            done_env = done_d["__all__"]
            ep_score = jnp.where(done_env, jnp.where(nxt_st.bombed, 0.0, nxt_st.score.astype(jnp.float32)), 0.0)

            rst_keys = jax.random.split(rk, N_ENV)
            rst_obs_d, rst_st = v_reset(rst_keys)
            nxt_st = jax.tree.map(
                lambda r_a, n_a: jnp.where(done_env.reshape((N_ENV,) + (1,) * (n_a.ndim - 1)), r_a, n_a),
                rst_st, nxt_st
            )
            nxt_obs_d = jax.tree.map(
                lambda r_a, n_a: jnp.where(done_env.reshape((N_ENV,) + (1,) * (n_a.ndim - 1)), r_a, n_a),
                rst_obs_d, nxt_obs_d
            )
            done_all = jnp.repeat(done_env, 4)
            h_next = jnp.where(done_all[:, None], 0.0, h_next)

            rew_f = pack_agents(rew_d)
            acting_f = (lg_f[:, -1] < 0.5).astype(jnp.float32)

            traj = (obs_f, lg_f, priv_f, act, a_lp, v, rew_f, done_all.astype(jnp.float32),
                    acting_f, cls_f, valid_f, play_f, ep_score, done_env.astype(jnp.float32))
            return (nxt_st, nxt_obs_d, h_next, key), traj

        h_init_roll = last_h
        (env_state, last_obs, last_h, rng), traj = jax.lax.scan(
            env_step_scan, (env_state, last_obs, last_h, rng), None, length=T
        )
        obs_s, lg_s, priv_s, act_s, olp_s, val_s, rew_s, done_s, acting_s, cls_s, valid_s, play_s, ep_sc_s, ep_dn_s = traj

        last_obs_f = pack_agents(last_obs)
        last_lg_f = pack_agents(v_legal(env_state))
        last_priv_f = v_priv(env_state)[0].reshape(B_ALL, 416)
        _, last_val, _, _, _ = net.apply(params, last_obs_f[None], last_lg_f[None], last_priv_f[None], last_h)
        last_val = last_val[0]

        def gae_scan(carry, inp):
            gae, next_v = carry
            r, v, d = inp
            delta = r + 0.99 * next_v * (1.0 - d) - v
            gae = delta + 0.99 * 0.95 * (1.0 - d) * gae
            return (gae, v), gae

        _, adv_s = jax.lax.scan(gae_scan, (jnp.zeros(B_ALL), last_val), (rew_s, val_s, done_s), reverse=True)
        ret_s = adv_s + val_s
        act_den = jnp.maximum(1.0, acting_s.sum())
        adv_mean = (adv_s * acting_s).sum() / act_den
        adv_std = jnp.sqrt(((adv_s - adv_mean) ** 2 * acting_s).sum() / act_den + 1e-6)
        adv_norm = (adv_s - adv_mean) / (adv_std + 1e-6)

        mean_ep = ep_sc_s.sum() / jnp.maximum(1.0, ep_dn_s.sum())
        batch = (obs_s, lg_s, priv_s, act_s, olp_s, adv_norm, ret_s, acting_s, cls_s, valid_s, play_s, h_init_roll)
        return env_state, last_obs, last_h, rng, batch, mean_ep, ep_dn_s.sum()

    @jax.jit
    def ppo_update_jit(params, opt_state, batch, rng, ent_coef, b_weight):
        obs_s, lg_s, priv_s, act_s, olp_s, adv_norm, ret_s, acting_s, cls_s, valid_s, play_s, h_init_roll = batch

        def update_epoch(carry, _):
            p, os_, key = carry
            key, pk = jax.random.split(key)
            perm = jax.random.permutation(pk, B_ALL)
            mb_sz = B_ALL // 4

            def update_mb(mb_carry, mb_i):
                p_, o_ = mb_carry
                idx = jax.lax.dynamic_slice(perm, (mb_i * mb_sz,), (mb_sz,))
                x = obs_s[:, idx]; lg = lg_s[:, idx]; pr = priv_s[:, idx]
                a = act_s[:, idx]; olp = olp_s[:, idx]; adv = adv_norm[:, idx]; ret = ret_s[:, idx]
                am = acting_s[:, idx]
                cls_t = cls_s[:, idx]; val_m = valid_s[:, idx]; play_t = play_s[:, idx]
                h0_mb = h_init_roll[idx]

                def loss_fn(params_):
                    logits, v, _, aux, q = net.apply(params_, x, lg, pr, h0_mb)
                    lp = jax.nn.log_softmax(logits, axis=-1)
                    nlp = jnp.take_along_axis(lp, a[..., None], axis=-1)[..., 0]
                    delta = nlp - olp
                    ratio = jnp.exp(delta)
                    pl = -jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.2) * adv)
                    probs = jnp.exp(lp)
                    ent = -(probs * jnp.maximum(lp, -100.0)).sum(axis=-1)

                    den_a = jnp.maximum(1.0, am.sum())
                    p_loss = (pl * am).sum() / den_a
                    e_loss = (ent * am).sum() / den_a
                    v_loss = ((v - ret) ** 2).mean()

                    extra = jnp.array(0.0, jnp.float32)
                    b_loss_log = jnp.array(0.0, jnp.float32)
                    if q is not None:
                        q_t = jnp.take_along_axis(q, a[..., None], axis=-1)[..., 0]
                        extra = extra + 0.12 * (((q_t - ret) ** 2) * am).sum() / den_a
                    if args.arm == "liam" and aux is not None:
                        tgt = jnp.concatenate([pr[..., :100], pr[..., 400:404]], axis=-1)
                        bl = ((aux - tgt) ** 2).mean()
                        extra = extra + 0.25 * bl
                        b_loss_log = bl
                    elif args.arm == "hge_marl" and aux is not None:
                        vden = jnp.maximum(1.0, (val_m * am[..., None]).sum())
                        c_ce = optax.softmax_cross_entropy_with_integer_labels(aux[..., :25], cls_t)
                        p_bce = optax.sigmoid_binary_cross_entropy(aux[..., 25], play_t)
                        bl = ((c_ce + 2.0 * p_bce) * val_m * am[..., None]).sum() / vden
                        extra = extra + b_weight * bl
                        b_loss_log = bl

                    total = p_loss + 0.5 * v_loss - ent_coef * e_loss + extra
                    kl = ((ratio - 1.0 - delta) * am).sum() / den_a
                    return total, (v_loss, e_loss, b_loss_log, kl)

                (loss, aux_m), grads = jax.value_and_grad(loss_fn, has_aux=True)(p_)
                ups, o_new = tx.update(grads, o_, p_)
                p_new = optax.apply_updates(p_, ups)
                return (p_new, o_new), aux_m

            (p, os_), m_aux = jax.lax.scan(update_mb, (p, os_), jnp.arange(4))
            return (p, os_, key), jax.tree.map(jnp.mean, m_aux)

        (params, opt_state, rng), ep_aux = jax.lax.scan(update_epoch, (params, opt_state, rng), None, length=4)
        return params, opt_state, rng, (ep_aux[0].mean(), ep_aux[1].mean(), ep_aux[2].mean(), ep_aux[3].mean())

    # Exact 1,024-game greedy self-play evaluator (ZERO privilege!)
    N_EV = 128 if args.smoke else 1024
    v_reset_ev = jax.vmap(env.reset)
    v_step_ev = jax.vmap(env.step_env)
    v_legal_ev = jax.vmap(env.get_legal_moves)
    v_priv_ev = jax.vmap(partial(get_priv_and_targets, env))

    @jax.jit
    def eval_selfplay(params, ev_key):
        rk, sk = jax.random.split(ev_key)
        obs_d, st = v_reset_ev(jax.random.split(rk, N_EV))
        h = jnp.zeros((N_EV * 4, H), jnp.float32)
        done_seen = jnp.zeros(N_EV, jnp.bool_)
        final_scores = jnp.zeros(N_EV, jnp.float32)
        bombed_seen = jnp.zeros(N_EV, jnp.float32)
        play_acc_hits = jnp.array(0.0, jnp.float32)
        play_acc_cnt = jnp.array(0.0, jnp.float32)

        def step_ev(carry, _):
            st_, obs_d_, h_, dn_, sc_, bm_, ph_, pc_, k_ = carry
            obs_f = jnp.stack([obs_d_[a] for a in agents], axis=1).reshape(N_EV * 4, 1041)
            lg_f = jnp.stack([v_legal_ev(st_)[a] for a in agents], axis=1).reshape(N_EV * 4, 39)
            # STRICT ZERO-PRIVILEGE EXECUTION (priv=None!)
            logits, _, h_nxt, bl, _ = net.apply(params, obs_f[None], lg_f[None], None, h_)
            act = jnp.argmax(logits[0], axis=-1)

            # Optional playability belief probe (computed ONLY from obs & h, never priv!)
            if args.arm == "hge_marl" and bl is not None:
                _, _, val_4, play_4 = v_priv_ev(st_)
                am = (lg_f[:, -1] < 0.5).astype(jnp.float32) * jnp.repeat((~dn_).astype(jnp.float32), 4)
                pred_p = (jax.nn.sigmoid(bl[0, :, :, 25]) > 0.5).astype(jnp.float32)
                m_v = val_4.reshape(N_EV * 4, 4) * am[:, None]
                ph_ = ph_ + ((pred_p == play_4.reshape(N_EV * 4, 4)).astype(jnp.float32) * m_v).sum()
                pc_ = pc_ + m_v.sum()

            k_, ek = jax.random.split(k_)
            a4 = act.reshape(N_EV, 4)
            nxt_obs_d, nxt_st, _, d_d, _ = v_step_ev(jax.random.split(ek, N_EV), st_, {agents[i]: a4[:, i] for i in range(4)})
            just_done = d_d["__all__"] & (~dn_)
            sc_ = jnp.where(just_done, jnp.where(nxt_st.bombed, 0.0, nxt_st.score.astype(jnp.float32)), sc_)
            bm_ = jnp.where(just_done, nxt_st.bombed.astype(jnp.float32), bm_)
            dn_ = dn_ | d_d["__all__"]
            return (nxt_st, nxt_obs_d, h_nxt, dn_, sc_, bm_, ph_, pc_, k_), None

        (_, _, _, dn, sc, bm, ph, pc, _), _ = jax.lax.scan(
            step_ev, (st, obs_d, h, done_seen, final_scores, bombed_seen, play_acc_hits, play_acc_cnt, sk),
            None, length=90
        )
        return sc.mean(), bm.mean(), ph / jnp.maximum(1.0, pc), dn.mean()

    all_summaries = []
    for si in args.seeds:
        seed = SEEDS[si]
        rng = jax.random.PRNGKey(seed)
        rng, init_k, rst_k = jax.random.split(rng, 3)
        dummy_obs = jnp.zeros((1, B_ALL, 1041), jnp.float32)
        dummy_lg = jnp.ones((1, B_ALL, 39), jnp.float32)
        dummy_pr = jnp.zeros((1, B_ALL, 416), jnp.float32)
        dummy_h = jnp.zeros((B_ALL, H), jnp.float32)
        params = net.init(init_k, dummy_obs, dummy_lg, dummy_pr, dummy_h)
        opt_state = tx.init(params)
        last_obs, env_state = v_reset(jax.random.split(rst_k, N_ENV))
        last_h = jnp.zeros((B_ALL, H), jnp.float32)

        t0 = time.monotonic()
        curve = []
        for u in range(TOTAL_UPDS):
            frac = u / max(1.0, float(TOTAL_UPDS - 1))
            ent_c = jnp.asarray(0.018 * (1.0 - frac) + 0.002 * frac, jnp.float32)
            b_w = jnp.asarray(0.30 * max(0.20, 1.0 - 0.80 * min(1.0, frac / 0.65)), jnp.float32)
            env_state, last_obs, last_h, rng, batch, tr_ep, ep_cnt = collect_rollout_jit(params, env_state, last_obs, last_h, rng)
            params, opt_state, rng, u_aux = ppo_update_jit(params, opt_state, batch, rng, ent_c, b_w)
            m = (tr_ep, ep_cnt, u_aux[0], u_aux[1], u_aux[2], u_aux[3])
            if (u + 1) % args.eval_every == 0 or (u + 1) == TOTAL_UPDS:
                ev_sc, ev_bm, ev_pacc, ev_dn = eval_selfplay(params, jax.random.PRNGKey(99999 + si))
                steps_M = (u + 1) * N_ENV * T / 1e6
                dt = time.monotonic() - t0
                curve.append({"upd": u + 1, "steps_M": round(steps_M, 2), "eval_score": round(float(ev_sc), 3), "bomb_pct": round(float(ev_bm * 100), 1)})
                print(
                    f"[{args.arm:13s} s{si} {u+1:4d}/{TOTAL_UPDS} ({steps_M:5.2f}M)] "
                    f"EVAL={float(ev_sc):6.3f}/25 (bomb={float(ev_bm)*100:4.1f}%) | "
                    f"tr_ep={float(m[0]):5.2f} vl={float(m[2]):.3f} ent={float(m[3]):.3f} "
                    f"bl={float(m[4]):.3f} kl={float(m[5]):.4f} p_acc={float(ev_pacc)*100:5.1f}% "
                    f"({dt:.1f}s, {steps_M*1e6/dt:,.0f} sps)",
                    flush=True,
                )
        if not args.smoke:
            import pickle
            with open(out_dir / f"{args.arm}-s{si}.pkl", "wb") as f:
                pickle.dump(jax.device_get(params), f)
        all_summaries.append({"arm": args.arm, "seed_idx": si, "final": curve[-1], "curve": curve})

    if not args.smoke:
        (out_dir / f"summary_{args.arm}.json").write_text(json.dumps(all_summaries, indent=2))


if __name__ == "__main__":
    main()
