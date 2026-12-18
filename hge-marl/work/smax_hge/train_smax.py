"""
Official JaxMARL SMAX / SMACv2 Benchmark (StarCraft II Multi-Agent Micro)
Pure-GPU jax.lax.scan Training & Evaluation (Exact Win Rate % + Episode Return):
  - ippo_rnn  (Official JaxMARL Recurrent-IPPO baseline)
  - mappo     (Yu et al., NeurIPS 2022: Flat GRU + CTDE world_state Critic)
  - liam      (Papoudakis et al., ICML 2021: Flat GRU + Latent world_state Reconstruction)
  - hge_marl  (OURS: Heterogeneous Entity Transformer [Ally Entities x Enemy Entities]
               + Ally-to-Ally & Enemy-to-Enemy Relational Self-Attention
               + Factorized Enemy-Pointer Attack Head [Permutation-Equivariant over Enemies!]
               + Annealed Explicit Global-Enemy Belief Filter [predicts unobserved enemy pos/HP/alive]
               + CTDE Privileged Dueling-Q Critic)

Strict Public Benchmark Rules:
  - Execution uses ONLY each agent's official local partial-sight observation (ZERO world_state!).
  - Evaluates 512 held-out episodes on exact official SMAC Win Rate (%) and Return!
"""
import os, sys, time, json, math, argparse, pickle
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hanabi_hge" / "vendor"))
from jaxmarl.environments.smax import HeuristicEnemySMAX, map_name_to_scenario

SEEDS = [103, 211, 307]


def extract_enemy_targets(state, n_ally: int, n_enemy: int):
    """
    Training-only ground-truth global enemy targets from state.state (NEVER given to actor at execution!):
      Returns (n_enemy, 4): [alive, health_ratio, pos_x_norm, pos_y_norm]
    """
    inner = state.state
    alive = inner.unit_alive[n_ally:].astype(jnp.float32)            # (n_enemy,)
    hp = inner.unit_health[n_ally:].astype(jnp.float32) / 100.0      # normalized HP
    pos = inner.unit_positions[n_ally:].astype(jnp.float32) / 32.0   # normalized coords
    return jnp.concatenate([alive[:, None], hp[:, None], pos], axis=-1)  # (n_enemy, 4)


class BaselineSMAX(nn.Module):
    arch: str
    n_act: int
    ws_dim: int
    hidden: int = 256

    @nn.compact
    def __call__(self, obs, avail, ws, h0):
        x = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden)(obs)))
        x = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden)(x)))
        rnn = nn.RNN(nn.GRUCell(features=self.hidden), time_major=True, return_carry=True)
        h_final, z = rnn(x, initial_carry=h0)

        liam_rec = None
        if self.arch == "liam":
            zm = nn.silu(nn.Dense(96, name="liam_enc")(z))
            act_in = jnp.concatenate([z, zm], axis=-1)
            if ws is not None:
                liam_rec = nn.Dense(self.ws_dim, name="liam_dec")(nn.silu(nn.Dense(192, name="liam_dec1")(zm)))
        else:
            act_in = z

        a_h = nn.silu(nn.Dense(self.hidden, name="act_h")(act_in))
        logits = nn.Dense(self.n_act, kernel_init=nn.initializers.orthogonal(0.01), name="act_out")(a_h)
        logits = jnp.where(avail > 0.5, logits, -1e9)

        if ws is None and self.arch == "mappo":
            return logits, None, h_final, None, None

        if self.arch == "mappo":
            w_emb = nn.silu(nn.LayerNorm()(nn.Dense(192, name="ws_enc")(ws)))
            c_in = jnp.concatenate([z, w_emb], axis=-1)
        else:
            c_in = act_in
        c_h = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden, name="c_h1")(c_in)))
        v = nn.Dense(1, name="v_head")(c_h)[..., 0]
        return logits, v, h_final, liam_rec, None


class HGESMAX(nn.Module):
    """
    HGE-MARL on Official SMAX / SMACv2:
      1. Exact entity slicing from official SMAX local obs:
           - Ally Entities:  obs[..., 0 : (n_ally-1)*13]  -> (n_ally-1, 13)
           - Enemy Entities: obs[..., (n_ally-1)*13 : (n_ally+n_enemy-1)*13] -> (n_enemy, 13)
           - Self Features:  obs[..., -10:] -> (10,)
      2. Heterogeneous Entity Transformer:
           - Shared AllyEncoder + Ally-to-Ally Relational Self-Attention
           - Shared EnemyEncoder + Enemy-to-Enemy Self-Attention
           - Annealed Explicit Enemy-Belief Filter (predicts global alive/HP/pos of each enemy even when out of sight!)
      3. Factorized Entity-Pointer Action Head:
           - Movement / Stop actions (0..4) from fused global GRU context z
           - Attack/Target Enemy e (5 .. 5+n_enemy-1) from SHARED Enemy-Pointer Head([z, enemy_rel_e, enemy_raw_e, b_e]) -> 1!
      4. Training-only CTDE world_state Dueling-Q Critic
    """
    n_ally: int
    n_enemy: int
    hidden: int = 256
    edim: int = 96

    @nn.compact
    def __call__(self, obs, avail, ws, h0):
        T, B, _ = obs.shape
        na_m1 = self.n_ally - 1
        ne = self.n_enemy
        n_act = 5 + ne

        ally_raw = obs[..., : na_m1 * 13].reshape(T, B, na_m1, 13)
        enemy_raw = obs[..., na_m1 * 13 : (na_m1 + ne) * 13].reshape(T, B, ne, 13)
        self_raw = obs[..., -10:]

        # 1. Shared Ally & Enemy Entity Encoders
        ae = nn.silu(nn.LayerNorm()(nn.Dense(self.edim, name="ally_enc1")(ally_raw)))
        ae = nn.silu(nn.LayerNorm()(nn.Dense(self.edim, name="ally_enc2")(ae)))      # (T, B, na-1, E)

        ee = nn.silu(nn.LayerNorm()(nn.Dense(self.edim, name="enemy_enc1")(enemy_raw)))
        ee = nn.silu(nn.LayerNorm()(nn.Dense(self.edim, name="enemy_enc2")(ee)))     # (T, B, ne, E)

        # 2. Fast 4-head Ally-to-Ally & Enemy-to-Enemy Relational Self-Attention (einsum -> fast XLA compile!)
        hd = self.edim // 4
        def rel_self_attn(toks, name_prefix):
            N_tok = toks.shape[2]
            q = nn.Dense(self.edim, name=f"{name_prefix}_q")(toks).reshape(T, B, N_tok, 4, hd)
            k = nn.Dense(self.edim, name=f"{name_prefix}_k")(toks).reshape(T, B, N_tok, 4, hd)
            v = nn.Dense(self.edim, name=f"{name_prefix}_v")(toks).reshape(T, B, N_tok, 4, hd)
            s = jnp.einsum("tbnhd,tbmhd->tbhnm", q, k) * (hd ** -0.5)
            w = jax.nn.softmax(s, axis=-1)
            o = jnp.einsum("tbhnm,tbmhd->tbnhd", w, v).reshape(T, B, N_tok, self.edim)
            o = nn.Dense(self.edim, name=f"{name_prefix}_o")(o)
            x = nn.LayerNorm(name=f"{name_prefix}_ln1")(toks + o)
            ff = nn.Dense(self.edim, name=f"{name_prefix}_ff2")(nn.silu(nn.Dense(self.edim * 2, name=f"{name_prefix}_ff1")(x)))
            return nn.LayerNorm(name=f"{name_prefix}_ln2")(x + ff)

        ae_rel = rel_self_attn(ae, "ally_rel")
        ee_rel = rel_self_attn(ee, "enemy_rel")

        # 3. Self Recurrent Backbone (tracks battle history & out-of-sight enemy memory!)
        # Pool visible allies & enemies (mean + max) + self features + avail mask -> SelfGRU
        g_feat = jnp.concatenate([
            self_raw, avail,
            ae_rel.mean(axis=2), ae_rel.max(axis=2),
            ee_rel.mean(axis=2), ee_rel.max(axis=2),
        ], axis=-1)
        g_in = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden, name="g_enc")(g_feat)))
        rnn = nn.RNN(nn.GRUCell(features=self.hidden), time_major=True, return_carry=True, name="self_gru")
        h_final, z = rnn(g_in, initial_carry=h0)  # (T, B, H)

        # 4. Annealed Explicit Global-Enemy Belief Filter (predicts alive + HP + x,y for each enemy slot!)
        z_e = jnp.broadcast_to(z[:, :, None, :], (T, B, ne, self.hidden))
        b_in = jnp.concatenate([z_e, ee_rel, enemy_raw], axis=-1)
        b_pred = nn.Dense(4, name="belief_out")(nn.silu(nn.Dense(96, name="belief_h")(b_in)))  # [alive_logit, hp, x, y]
        b_feat = jax.lax.stop_gradient(jnp.concatenate([
            jax.nn.sigmoid(b_pred[..., 0:1]),
            b_pred[..., 1:4],
        ], axis=-1))

        # 5. Factorized Entity-Pointer Action Head!
        # Move/Stop (0..4):
        m_h = nn.silu(nn.Dense(128, name="move_h")(z))
        l_move = nn.Dense(5, kernel_init=nn.initializers.orthogonal(0.01), name="move_out")(m_h)  # (T, B, 5)
        # Attack Enemy e (5 .. 5+ne-1) — SHARED permutation-equivariant Enemy Pointer Scorer!
        ptr_in = jnp.concatenate([z_e, ee_rel, enemy_raw, b_feat], axis=-1)
        ptr_h = nn.silu(nn.LayerNorm()(nn.Dense(128, name="ptr_h")(ptr_in)))
        l_atk = nn.Dense(1, kernel_init=nn.initializers.orthogonal(0.01), name="ptr_out")(ptr_h)[..., 0]  # (T, B, ne)

        logits = jnp.concatenate([l_move, l_atk], axis=-1)  # (T, B, 5+ne)
        logits = jnp.where(avail > 0.5, logits, -1e9)

        if ws is None:
            return logits, None, h_final, b_pred, None

        # 6. Training-only CTDE Privileged world_state Dueling-Q Critic
        w_emb = nn.silu(nn.LayerNorm()(nn.Dense(192, name="ws_enc1")(ws)))
        w_emb = nn.silu(nn.LayerNorm()(nn.Dense(192, name="ws_enc2")(w_emb)))
        c_h = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden, name="c_h1")(
            jnp.concatenate([z, ae_rel.mean(axis=2), ee_rel.mean(axis=2), w_emb], axis=-1)
        )))
        c_h = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden, name="c_h2")(c_h)))
        v = nn.Dense(1, name="v_head")(c_h)[..., 0]
        aq = nn.Dense(n_act, kernel_init=nn.initializers.orthogonal(0.01), name="aq_head")(c_h)
        pi = jax.nn.softmax(jax.lax.stop_gradient(logits), axis=-1)
        q = v[..., None] + jnp.where(avail > 0.5, aq - jnp.sum(pi * aq, axis=-1, keepdims=True), 0.0)
        return logits, v, h_final, b_pred, q


def build_smax_net(arm: str, env):
    n_ally, n_enemy = env.num_allies, env.num_enemies
    n_act = env.action_space(env.agents[0]).n
    ws_dim = env.reset(jax.random.PRNGKey(0))[0]['world_state'].shape[0]
    if arm in ("ippo_rnn", "mappo", "liam"):
        return BaselineSMAX(arch=arm, n_act=n_act, ws_dim=ws_dim, hidden=256), 256
    if arm == "hge_marl":
        return HGESMAX(n_ally=n_ally, n_enemy=n_enemy, hidden=256, edim=96), 256
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="SMAX map name (e.g., smacv2_10_units, 3s5z_vs_3s6z)")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n_env", type=int, default=128)
    ap.add_argument("--rollout_len", type=int, default=128)
    ap.add_argument("--updates", type=int, default=650)  # 128 * 128 * 650 = 10.65M env steps (~106M agent steps on 10v10!)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--out", default="runs/smax_v1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    sc = map_name_to_scenario(args.map)
    env = HeuristicEnemySMAX(scenario=sc)
    agents = env.agents
    n_ally, n_enemy = env.num_allies, env.num_enemies
    obs_dim = env.observation_space(agents[0]).shape[0]
    ws_dim = env.reset(jax.random.PRNGKey(0))[0]['world_state'].shape[0]
    n_act = env.action_space(agents[0]).n

    assert obs_dim == (n_ally - 1 + n_enemy) * 13 + 10, f"Unexpected obs_dim {obs_dim}"
    assert n_act == 5 + n_enemy, f"Unexpected n_act {n_act}"

    net, H = build_smax_net(args.arm, env)
    out_dir = Path(__file__).resolve().parent / args.out / args.map
    out_dir.mkdir(parents=True, exist_ok=True)

    N_ENV = 16 if args.smoke else args.n_env
    T = 32 if args.smoke else args.rollout_len
    TOTAL_UPDS = 3 if args.smoke else args.updates
    B_ALL = N_ENV * n_ally

    v_reset = jax.vmap(env.reset)
    v_step_env = jax.vmap(env.step_env)
    v_avail = jax.vmap(env.get_avail_actions)

    def pack_agents(d):
        arr = jnp.stack([d[a] for a in agents], axis=1)
        return arr.reshape((B_ALL,) + arr.shape[2:])

    def unpack_acts(a_flat):
        a_n = a_flat.reshape(N_ENV, n_ally)
        return {agents[i]: a_n[:, i] for i in range(n_ally)}

    sched = optax.warmup_cosine_decay_schedule(
        init_value=1e-4, peak_value=6e-4,
        warmup_steps=min(15 * 16, max(1, TOTAL_UPDS * 4)),
        decay_steps=max(20, TOTAL_UPDS * 16),
        end_value=5e-5,
    )
    tx = optax.chain(optax.clip_by_global_norm(0.7), optax.adamw(learning_rate=sched, weight_decay=1e-4, eps=1e-5))

    @jax.jit
    def collect_rollout_jit(params, env_state, last_obs, last_h, rng):
        def env_step_scan(carry, _):
            st, obs_d, h, key = carry
            obs_f = pack_agents(obs_d)                          # (B_ALL, obs_dim)
            av_f = pack_agents(v_avail(st)).astype(jnp.float32) # (B_ALL, n_act)
            ws_f = jnp.repeat(obs_d["world_state"], n_ally, axis=0)  # (B_ALL, ws_dim)
            # Ground-truth enemy targets for training-only belief head: (N_ENV, n_enemy, 4) -> repeat n_ally
            e_tgt = jnp.repeat(jax.vmap(lambda s: extract_enemy_targets(s, n_ally, n_enemy))(st), n_ally, axis=0)
            alive_f = st.state.unit_alive[:, :n_ally].reshape(B_ALL).astype(jnp.float32)

            logits, v, h_next, _, _ = net.apply(params, obs_f[None], av_f[None], ws_f[None], h)
            logits = logits[0]; v = v[0]
            key, sk, ek, rk = jax.random.split(key, 4)
            lp = jax.nn.log_softmax(logits, axis=-1)
            act = jax.random.categorical(sk, logits, axis=-1)
            a_lp = jnp.take_along_axis(lp, act[:, None], axis=-1)[:, 0]

            step_keys = jax.random.split(ek, N_ENV)
            # Call step_env directly (NO hidden auto-reset) so win check is 100% EXACT!
            nxt_obs_d, nxt_st, rew_d, done_d, _ = v_step_env(step_keys, st, unpack_acts(act))
            done_env = done_d["__all__"]                        # (N_ENV,)
            won_env = done_env & (~jnp.any(nxt_st.state.unit_alive[:, n_ally:], axis=-1))

            # Explicit clean reset for finished envs!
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
            done_all = jnp.repeat(done_env, n_ally)
            h_next = jnp.where(done_all[:, None], 0.0, h_next)

            rew_f = pack_agents(rew_d)
            traj = (obs_f, av_f, ws_f, act, a_lp, v, rew_f, done_all.astype(jnp.float32),
                    alive_f, e_tgt, won_env.astype(jnp.float32), done_env.astype(jnp.float32))
            return (nxt_st, nxt_obs_d, h_next, key), traj

        h_init = last_h
        (env_state, last_obs, last_h, rng), traj = jax.lax.scan(
            env_step_scan, (env_state, last_obs, last_h, rng), None, length=T
        )
        obs_s, av_s, ws_s, act_s, olp_s, val_s, rew_s, done_s, alive_s, etgt_s, won_s, dn_e_s = traj

        last_obs_f = pack_agents(last_obs)
        last_av_f = pack_agents(v_avail(env_state)).astype(jnp.float32)
        last_ws_f = jnp.repeat(last_obs["world_state"], n_ally, axis=0)
        _, last_val, _, _, _ = net.apply(params, last_obs_f[None], last_av_f[None], last_ws_f[None], last_h)
        last_val = last_val[0]

        def gae_scan(carry, inp):
            gae, next_v = carry
            r, v, d = inp
            delta = r + 0.99 * next_v * (1.0 - d) - v
            gae = delta + 0.99 * 0.95 * (1.0 - d) * gae
            return (gae, v), gae

        _, adv_s = jax.lax.scan(gae_scan, (jnp.zeros(B_ALL), last_val), (rew_s, val_s, done_s), reverse=True)
        ret_s = adv_s + val_s
        den = jnp.maximum(1.0, alive_s.sum())
        am = (adv_s * alive_s).sum() / den
        asd = jnp.sqrt(((adv_s - am) ** 2 * alive_s).sum() / den + 1e-6)
        adv_norm = (adv_s - am) / (asd + 1e-6)

        tr_win = won_s.sum() / jnp.maximum(1.0, dn_e_s.sum())
        batch = (obs_s, av_s, ws_s, act_s, olp_s, adv_norm, ret_s, alive_s, etgt_s, h_init)
        return env_state, last_obs, last_h, rng, batch, tr_win, dn_e_s.sum()

    @jax.jit
    def ppo_update_jit(params, opt_state, batch, rng, ent_coef, b_weight):
        obs_s, av_s, ws_s, act_s, olp_s, adv_norm, ret_s, alive_s, etgt_s, h_init = batch

        def update_epoch(carry, _):
            p, os_, key = carry
            key, pk = jax.random.split(key)
            perm = jax.random.permutation(pk, B_ALL)
            mb_sz = B_ALL // 4

            def update_mb(mb_carry, mb_i):
                p_, o_ = mb_carry
                idx = jax.lax.dynamic_slice(perm, (mb_i * mb_sz,), (mb_sz,))
                x = obs_s[:, idx]; av = av_s[:, idx]; ws = ws_s[:, idx]
                a = act_s[:, idx]; olp = olp_s[:, idx]; adv = adv_norm[:, idx]; ret = ret_s[:, idx]
                al = alive_s[:, idx]; et = etgt_s[:, idx]; h0_mb = h_init[idx]

                def loss_fn(params_):
                    logits, v, _, aux, q = net.apply(params_, x, av, ws, h0_mb)
                    lp = jax.nn.log_softmax(logits, axis=-1)
                    nlp = jnp.take_along_axis(lp, a[..., None], axis=-1)[..., 0]
                    delta = nlp - olp
                    ratio = jnp.exp(delta)
                    pl = -jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.2) * adv)
                    probs = jnp.exp(lp)
                    ent = -(probs * jnp.maximum(lp, -100.0)).sum(axis=-1)

                    den = jnp.maximum(1.0, al.sum())
                    p_loss = (pl * al).sum() / den
                    e_loss = (ent * al).sum() / den
                    v_loss = (((v - ret) ** 2) * al).sum() / den

                    extra = jnp.array(0.0, jnp.float32)
                    b_log = jnp.array(0.0, jnp.float32)
                    if q is not None:
                        qt = jnp.take_along_axis(q, a[..., None], axis=-1)[..., 0]
                        extra = extra + 0.12 * (((qt - ret) ** 2) * al).sum() / den
                    if args.arm == "liam" and aux is not None:
                        bl = (((aux - ws) ** 2).mean(axis=-1) * al).sum() / den
                        extra = extra + 0.25 * bl
                        b_log = bl
                    elif args.arm == "hge_marl" and aux is not None:
                        # aux: (T, mb, ne, 4) -> [alive_logit, hp, x, y]
                        a_bce = optax.sigmoid_binary_cross_entropy(aux[..., 0], et[..., 0]).mean(axis=-1)
                        reg = ((aux[..., 1:4] - et[..., 1:4]) ** 2).mean(axis=(-1, -2))
                        bl = ((a_bce + reg) * al).sum() / den
                        extra = extra + b_weight * bl
                        b_log = bl

                    total = p_loss + 0.5 * v_loss - ent_coef * e_loss + extra
                    kl = ((ratio - 1.0 - delta) * al).sum() / den
                    return total, (v_loss, e_loss, b_log, kl)

                (loss, aux_m), grads = jax.value_and_grad(loss_fn, has_aux=True)(p_)
                ups, o_new = tx.update(grads, o_, p_)
                p_new = optax.apply_updates(p_, ups)
                return (p_new, o_new), aux_m

            (p, os_), m_aux = jax.lax.scan(update_mb, (p, os_), jnp.arange(4))
            return (p, os_, key), jax.tree.map(jnp.mean, m_aux)

        (params, opt_state, rng), ep_aux = jax.lax.scan(update_epoch, (params, opt_state, rng), None, length=4)
        return params, opt_state, rng, (ep_aux[0].mean(), ep_aux[1].mean(), ep_aux[2].mean(), ep_aux[3].mean())

    # Exact 512-episode greedy Win Rate & Return Evaluator (ZERO world_state!)
    N_EV = 64 if args.smoke else 512
    @jax.jit
    def eval_smax(params, ev_key):
        rk, sk = jax.random.split(ev_key)
        obs_d, st = v_reset(jax.random.split(rk, N_EV))
        h = jnp.zeros((N_EV * n_ally, H), jnp.float32)
        done_seen = jnp.zeros(N_EV, jnp.bool_)
        won_seen = jnp.zeros(N_EV, jnp.float32)
        ret_acc = jnp.zeros(N_EV, jnp.float32)

        def step_ev(carry, _):
            st_, obs_d_, h_, dn_, wn_, rt_, k_ = carry
            obs_f = jnp.stack([obs_d_[a] for a in agents], axis=1).reshape(N_EV * n_ally, obs_dim)
            av_f = jnp.stack([v_avail(st_)[a] for a in agents], axis=1).reshape(N_EV * n_ally, n_act).astype(jnp.float32)
            # STRICT ZERO-PRIVILEGE EXECUTION (ws=None!)
            logits, _, h_nxt, _, _ = net.apply(params, obs_f[None], av_f[None], None, h_)
            act = jnp.argmax(logits[0], axis=-1)
            k_, ek = jax.random.split(k_)
            a_n = act.reshape(N_EV, n_ally)
            nxt_obs_d, nxt_st, rew_d, d_d, _ = v_step_env(jax.random.split(ek, N_EV), st_, {agents[i]: a_n[:, i] for i in range(n_ally)})
            alive = (~dn_).astype(jnp.float32)
            rt_ = rt_ + rew_d[agents[0]] * alive
            just_done = d_d["__all__"] & (~dn_)
            won_now = ~jnp.any(nxt_st.state.unit_alive[:, n_ally:], axis=-1)
            wn_ = jnp.where(just_done, won_now.astype(jnp.float32), wn_)
            dn_ = dn_ | d_d["__all__"]
            return (nxt_st, nxt_obs_d, h_nxt, dn_, wn_, rt_, k_), None

        (_, _, _, dn, wn, rt, _), _ = jax.lax.scan(
            step_ev, (st, obs_d, h, done_seen, won_seen, ret_acc, sk), None, length=env.max_steps + 2
        )
        return wn.mean() * 100.0, rt.mean(), dn.mean()

    all_summaries = []
    for si in args.seeds:
        seed = SEEDS[si]
        rng = jax.random.PRNGKey(seed)
        rng, init_k, rst_k = jax.random.split(rng, 3)
        params = net.init(
            init_k,
            jnp.zeros((1, B_ALL, obs_dim), jnp.float32),
            jnp.ones((1, B_ALL, n_act), jnp.float32),
            jnp.zeros((1, B_ALL, ws_dim), jnp.float32),
            jnp.zeros((B_ALL, H), jnp.float32),
        )
        opt_state = tx.init(params)
        last_obs, env_state = v_reset(jax.random.split(rst_k, N_ENV))
        last_h = jnp.zeros((B_ALL, H), jnp.float32)

        t0 = time.monotonic()
        curve = []
        for u in range(TOTAL_UPDS):
            frac = u / max(1.0, float(TOTAL_UPDS - 1))
            ent_c = jnp.asarray(0.015 * (1.0 - frac) + 0.002 * frac, jnp.float32)
            b_w = jnp.asarray(0.25 * max(0.16, 1.0 - 0.84 * min(1.0, frac / 0.60)), jnp.float32)
            env_state, last_obs, last_h, rng, batch, tr_win, ep_cnt = collect_rollout_jit(params, env_state, last_obs, last_h, rng)
            params, opt_state, rng, u_aux = ppo_update_jit(params, opt_state, batch, rng, ent_c, b_w)
            if (u + 1) % args.eval_every == 0 or (u + 1) == TOTAL_UPDS:
                win_pct, ev_ret, ev_dn = eval_smax(params, jax.random.PRNGKey(55555 + si))
                steps_M = (u + 1) * N_ENV * T / 1e6
                dt = time.monotonic() - t0
                curve.append({"upd": u + 1, "steps_M": round(steps_M, 2), "win_pct": round(float(win_pct), 2), "ret": round(float(ev_ret), 3)})
                print(
                    f"[{args.map:15s} {args.arm:9s} s{si} {u+1:3d}/{TOTAL_UPDS} ({steps_M:5.2f}M)] "
                    f"WIN={float(win_pct):5.1f}% | RET={float(ev_ret):5.2f} | tr_win={float(tr_win)*100:4.1f}% "
                    f"vl={float(u_aux[0]):.3f} ent={float(u_aux[1]):.3f} bl={float(u_aux[2]):.3f} kl={float(u_aux[3]):.4f} "
                    f"({dt:.1f}s, {steps_M*1e6/dt:,.0f} sps)",
                    flush=True,
                )
        if not args.smoke:
            with open(out_dir / f"{args.arm}-s{si}.pkl", "wb") as f:
                pickle.dump(jax.device_get(params), f)
        all_summaries.append({"map": args.map, "arm": args.arm, "seed_idx": si, "final": curve[-1], "curve": curve})

    if not args.smoke:
        (out_dir / f"summary_{args.arm}.json").write_text(json.dumps(all_summaries, indent=2))


if __name__ == "__main__":
    main()
