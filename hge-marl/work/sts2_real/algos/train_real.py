import os, sys, time, json, math, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import env

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = True

SEEDS = [103, 211, 307, 419, 523]


def init_head(layer: nn.Linear, scale: float = 0.01):
    with torch.no_grad():
        layer.weight.mul_(scale)
        layer.bias.zero_()


class BaselineReal(nn.Module):
    """
    Standard Flat Academic MARL Baselines on StS2-Real (320-dim obs, 33 actions):
      - ippo  (de Witt et al., 2020)
      - rippo (Duan et al., 2016)
      - mappo (Yu et al., NeurIPS 2022)
      - coma  (Foerster et al., AAAI 2018)
      - liam  (Papoudakis et al., ICML 2021)
    """
    def __init__(self, arch: str, hidden: int = 256):
        super().__init__()
        self.arch = arch
        self.is_rnn = arch in ("rippo", "mappo", "coma", "liam")
        self.is_ctde = arch in ("mappo", "coma")
        self.is_coma = (arch == "coma")
        self.is_liam = (arch == "liam")
        self.dual = False
        self.use_belief = False
        self.hidden = hidden

        self.enc = nn.Sequential(
            nn.Linear(320, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        if self.is_rnn:
            self.gru = nn.GRU(hidden, hidden)
        else:
            self.mlp2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU())

        if self.is_liam:
            self.liam_enc = nn.Sequential(nn.Linear(hidden, 64), nn.SiLU())
            self.liam_dec = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 60)) # 3 teammates x 20 priv
            actor_in = hidden + 64
        else:
            actor_in = hidden

        self.actor = nn.Linear(actor_in, 33)
        init_head(self.actor, 0.01)

        if self.is_ctde:
            self.priv_enc = nn.Sequential(nn.Linear(80, 128), nn.LayerNorm(128), nn.SiLU())
            c_in = hidden + 128
        else:
            c_in = actor_in
        self.c_trunk = nn.Sequential(
            nn.Linear(c_in, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.v_head = nn.Linear(hidden, 2)
        if self.is_coma:
            self.aq_head = nn.Linear(hidden, 33)
            init_head(self.aq_head, 0.01)

    def init_hidden(self, B: int, device):
        return torch.zeros(1, B, self.hidden, device=device) if self.is_rnn else None

    def forward(self, obs, priv=None, h=None):
        z = self.enc(obs)
        if self.is_rnn:
            z, h_out = self.gru(z, h)
        else:
            z, h_out = self.mlp2(z), None

        liam_rec = None
        if self.is_liam:
            zm = self.liam_enc(z)
            act_in = torch.cat([z, zm], dim=-1)
            if priv is not None:
                liam_rec = self.liam_dec(zm)
        else:
            act_in = z

        legal = obs[..., :33] > 0.5
        logits = self.actor(act_in).masked_fill(~legal, -1e9)

        if priv is not None or not self.is_ctde:
            c_in = torch.cat([z, self.priv_enc(priv)], dim=-1) if self.is_ctde else act_in
            ch = self.c_trunk(c_in)
            v_raw = self.v_head(ch)
            v = torch.stack([v_raw[..., 0], v_raw[..., 1] * 0.0], dim=-1)
            q_cur, cf_adv = None, None
            if self.is_coma:
                aq = self.aq_head(ch)
                pi = F.softmax(logits.detach(), dim=-1)
                cf_adv = (aq - (pi * aq).sum(-1, keepdim=True)).masked_fill(~legal, 0.0)
                q_cur = v[..., 0:1] + cf_adv
            return logits, v, h_out, liam_rec, q_cur, cf_adv
        return logits, None, h_out, None, None, None


class HGEMARL(nn.Module):
    """
    HGE-MARL (Heterogeneous Graph-Entity Belief MARL) for Authentic Slay the Spire 2:
      1. Three Heterogeneous Entity Encoders:
           - CardEncoder (shared across 4 hand/draft slots -> c_0..c_3)
           - EnemyEncoder (shared across 3 live enemy slots -> m_0..m_2)
           - PartnerSlotGRU + Partner-to-Partner Relational Self-Attention (shared across 3 teammates -> p_0..p_2)
      2. Annealed Decoupled Partner Belief Filter:
           - Decodes each teammate's hidden Build[4] + Selfish Persona[4] + Deck Composition[4] + Relic Match[1]
      3. Heterogeneous Graph Cross-Attention (Self queries Cards, Enemies, and Relational Partner Tokens)
      4. Factorized Entity-Pointer Action Heads:
           - Untargeted Play / Draft head: shared scorer per card slot c_h (actions 0..3)
           - Card -> Enemy Pointer Head: shared bilinear scorer over all 4x3=12 (c_h, m_e) pairs (actions 4..15)
           - Card -> Partner Pointer Head: shared scorer over all 4x3=12 (c_h, p_r, b_r) pairs (actions 16..27)
           - Global End/Rest/Self-Smith/Keep head (actions 28, 29)
           - Relic / Campfire -> Partner Matcher: shared scorer over (relic_emb, p_r, b_r) (actions 30..32)
      5. CTDE Dual-Horizon + Dueling-Q Critic (separates Combat Micro V_cur vs Cross-Floor Climb V_fut)
    """
    def __init__(self, hidden: int = 256, cdim: int = 96, edim: int = 96, pdim: int = 128, dual: bool = True, use_belief: bool = True):
        super().__init__()
        self.arch = "hge_marl"
        self.is_rnn = True
        self.is_ctde = True
        self.is_coma = False
        self.is_liam = False
        self.dual = dual
        self.use_belief = use_belief
        self.hidden = hidden
        self.pdim = pdim
        self.bdim = 13  # build(4) + persona(4) + deck_counts(4) + relic_match(1)

        # 1. Self & Global Encoder: obs[..., 0:80] (33 legal + 47 global/self/relics)
        self.self_enc = nn.Sequential(
            nn.Linear(80, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.self_gru = nn.GRU(hidden, hidden)

        # 2. Shared Card Entity Encoder (24 dims per hand/draft slot x 4)
        self.card_enc = nn.Sequential(
            nn.Linear(24, cdim), nn.LayerNorm(cdim), nn.SiLU(),
            nn.Linear(cdim, cdim), nn.LayerNorm(cdim), nn.SiLU(),
        )

        # 3. Shared Enemy Entity Encoder (16 dims per enemy slot x 3)
        self.enemy_enc = nn.Sequential(
            nn.Linear(16, edim), nn.LayerNorm(edim), nn.SiLU(),
            nn.Linear(edim, edim), nn.LayerNorm(edim), nn.SiLU(),
        )

        # 4. Shared Partner Slot-GRU + Partner-to-Partner Relational Self-Attention (32 dims per teammate x 3)
        self.p_enc = nn.Sequential(
            nn.Linear(32, pdim), nn.LayerNorm(pdim), nn.SiLU(),
            nn.Linear(pdim, pdim), nn.LayerNorm(pdim), nn.SiLU(),
        )
        self.p_gru = nn.GRU(pdim, pdim)
        self.rel_attn = nn.MultiheadAttention(embed_dim=pdim, num_heads=4, batch_first=True)
        self.rel_norm1 = nn.LayerNorm(pdim)
        self.rel_ffn = nn.Sequential(nn.Linear(pdim, pdim * 2), nn.SiLU(), nn.Linear(pdim * 2, pdim))
        self.rel_norm2 = nn.LayerNorm(pdim)

        self.belief_head = nn.Sequential(nn.Linear(pdim + 6, 64), nn.SiLU(), nn.Linear(64, self.bdim))

        # 5. Heterogeneous Graph Cross-Attention into Self Context z
        # Fuse pooled cards, enemies, and cross-attended partners into z!
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_p = nn.Linear(pdim * 2 + self.bdim, hidden)
        self.v_p = nn.Linear(pdim * 2 + self.bdim, hidden)
        self.k_e = nn.Linear(edim, hidden)
        self.v_e = nn.Linear(edim, hidden)
        self.fuse = nn.Sequential(
            nn.Linear(hidden * 3 + cdim, hidden), nn.LayerNorm(hidden), nn.SiLU()
        )

        # 6. Factorized Entity-Pointer Action Heads
        # (a) Untargeted play / draft per hand slot h (actions 0..3)
        self.untargeted_head = nn.Sequential(nn.Linear(hidden + cdim, 96), nn.SiLU(), nn.Linear(96, 1))
        # (b) Card -> Enemy Pointer Head (actions 4..15, shared across all 4x3 pairs!)
        self.card_enemy_head = nn.Sequential(nn.Linear(hidden + cdim + edim, 128), nn.SiLU(), nn.Linear(128, 1))
        # (c) Card -> Partner Pointer Head (actions 16..27, shared across all 4x3 pairs!)
        self.card_partner_head = nn.Sequential(nn.Linear(hidden + cdim + pdim + self.bdim, 128), nn.SiLU(), nn.Linear(128, 1))
        # (d) Global End/Skip/Rest (28) & Self-Smith/Keep-Relic (29)
        self.global_act_head = nn.Sequential(nn.Linear(hidden, 96), nn.SiLU(), nn.Linear(96, 2))
        # (e) Relic / Campfire -> Partner Matcher (actions 30..32, shared across 3 teammates!)
        self.invest_partner_head = nn.Sequential(nn.Linear(hidden + 6 + pdim + 32 + self.bdim, 128), nn.SiLU(), nn.Linear(128, 1))

        for head in (self.untargeted_head[-1], self.card_enemy_head[-1], self.card_partner_head[-1],
                     self.global_act_head[-1], self.invest_partner_head[-1]):
            init_head(head, 0.01)

        # 7. Training-only CTDE Dual-Horizon + Dueling-Q Critic
        self.priv_enc = nn.Sequential(
            nn.Linear(80, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        self.c_trunk = nn.Sequential(
            nn.Linear(hidden + pdim * 2 + edim + 128, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.v_head = nn.Linear(hidden, 2)
        self.aq_head = nn.Linear(hidden, 33)
        init_head(self.aq_head, 0.01)

    def init_hidden(self, B: int, device):
        return torch.zeros(1, B, self.hidden + 3 * self.pdim, device=device)

    def relational_partners(self, hp):
        T, B, N, P = hp.shape
        x = hp.reshape(T * B, N, P)
        ao, _ = self.rel_attn(x, x, x, need_weights=False)
        x = self.rel_norm1(x + ao)
        x = self.rel_norm2(x + self.rel_ffn(x))
        return x.reshape(T, B, N, P)

    def forward(self, obs, priv=None, h=None):
        T, B, _ = obs.shape
        sf = obs[..., 0:80]
        relic_oh = obs[..., 59:65]                        # (T, B, 6) offered unique relic
        cf = obs[..., 80:176].reshape(T, B, 4, 24)        # 4 card entities
        ef = obs[..., 176:224].reshape(T, B, 3, 16)       # 3 enemy entities
        pf = obs[..., 224:320].reshape(T, B, 3, 32)       # 3 teammate entities

        h_s_in = h[..., :self.hidden].contiguous() if h is not None else None
        h_p_in = h[..., self.hidden:].reshape(1, B * 3, self.pdim).contiguous() if h is not None else None

        # Encode entities
        hs, hs_out = self.self_gru(self.self_enc(sf), h_s_in)       # (T, B, H)
        ce = self.card_enc(cf)                                      # (T, B, 4, C)
        ee = self.enemy_enc(ef)                                     # (T, B, 3, E)
        pe = self.p_enc(pf)                                         # (T, B, 3, P)
        hp_flat, hp_out = self.p_gru(pe.reshape(T, B * 3, self.pdim), h_p_in)
        hp = hp_flat.reshape(T, B, 3, self.pdim)
        h_out = torch.cat([hs_out, hp_out.reshape(1, B, 3 * self.pdim)], dim=-1)

        # Relational Partner Self-Attention (horizontal comparison across teammates!)
        hp_rel = self.relational_partners(hp)                       # (T, B, 3, P)

        # Explicit Partner Belief Filter (conditioned on offered_relic to predict relic match too!)
        rel_exp = relic_oh.unsqueeze(2).expand(T, B, 3, 6)
        b_logits = self.belief_head(torch.cat([hp_rel, rel_exp], dim=-1))  # (T, B, 3, 13)
        if self.use_belief:
            b_probs = torch.cat([
                F.softmax(b_logits[..., 0:4], dim=-1),
                F.softmax(b_logits[..., 4:8], dim=-1),
                torch.sigmoid(b_logits[..., 8:13]),
            ], dim=-1).detach()
        else:
            b_probs = torch.zeros_like(b_logits)

        # Cross-Attention: Self queries Partners & Enemies
        q = self.q_proj(hs).unsqueeze(2)                            # (T, B, 1, H)
        p_tok = torch.cat([hp_rel, pe, b_probs], dim=-1)
        kp = self.k_p(p_tok); vp = self.v_p(p_tok)
        aw_p = F.softmax((q * kp).sum(-1, keepdim=True) * (self.hidden ** -0.5), dim=2)
        ctx_p = (aw_p * vp).sum(dim=2)                              # (T, B, H)

        ke = self.k_e(ee); ve = self.v_e(ee)
        e_alive = (ef[..., 0:1] > 0.5)
        e_scores = (q * ke).sum(-1, keepdim=True) * (self.hidden ** -0.5)
        e_scores = e_scores.masked_fill(~e_alive, -1e4)
        aw_e = F.softmax(e_scores, dim=2)
        ctx_e = (aw_e * ve).sum(dim=2)                              # (T, B, H)

        z = self.fuse(torch.cat([hs, ctx_p, ctx_e, ce.mean(dim=2)], dim=-1))  # (T, B, H)

        # Factorized Entity-Pointer Logits (33 actions):
        z_4 = z.unsqueeze(2).expand(T, B, 4, self.hidden)
        l_un = self.untargeted_head(torch.cat([z_4, ce], dim=-1)).squeeze(-1)  # (T, B, 4) -> actions 0..3

        # Card (4) x Enemy (3) -> actions 4..15
        z_43 = z.unsqueeze(2).unsqueeze(3).expand(T, B, 4, 3, self.hidden)
        ce_43 = ce.unsqueeze(3).expand(T, B, 4, 3, ce.shape[-1])
        ee_43 = ee.unsqueeze(2).expand(T, B, 4, 3, ee.shape[-1])
        l_ce = self.card_enemy_head(torch.cat([z_43, ce_43, ee_43], dim=-1)).reshape(T, B, 12)

        # Card (4) x Partner (3) -> actions 16..27
        hp_43 = hp_rel.unsqueeze(2).expand(T, B, 4, 3, self.pdim)
        bp_43 = b_probs.unsqueeze(2).expand(T, B, 4, 3, self.bdim)
        l_cp = self.card_partner_head(torch.cat([z_43, ce_43, hp_43, bp_43], dim=-1)).reshape(T, B, 12)

        # Global actions 28, 29
        l_gl = self.global_act_head(z)  # (T, B, 2)

        # Relic / Campfire -> Partner Matcher (actions 30..32)
        z_3 = z.unsqueeze(2).expand(T, B, 3, self.hidden)
        l_inv = self.invest_partner_head(torch.cat([z_3, rel_exp, hp_rel, pf, b_probs], dim=-1)).squeeze(-1)  # (T, B, 3)

        logits = torch.cat([l_un, l_ce, l_cp, l_gl, l_inv], dim=-1)  # (T, B, 33)
        legal = obs[..., :33] > 0.5
        logits = logits.masked_fill(~legal, -1e9)

        if priv is not None:
            ch = self.c_trunk(torch.cat([z, hp_rel.mean(2), hp_rel.max(2).values, ee.mean(2), self.priv_enc(priv)], dim=-1))
            v_raw = self.v_head(ch)
            v = v_raw if self.dual else torch.stack([v_raw[..., 0], v_raw[..., 1] * 0.0], dim=-1)
            aq = self.aq_head(ch)
            pi = F.softmax(logits.detach(), dim=-1)
            q_cur = v[..., 0:1] + (aq - (pi * aq).sum(-1, keepdim=True)).masked_fill(~legal, 0.0)
            return logits, v, h_out, b_logits if self.use_belief else None, q_cur, None

        return logits, None, h_out, None, None, None


def build_net(arm: str):
    if arm in ("ippo", "rippo", "mappo", "coma", "liam"):
        return BaselineReal(arm, hidden=256)
    if arm == "hge_marl":
        return HGEMARL(hidden=256, cdim=96, edim=96, pdim=128, dual=True, use_belief=True)
    if arm == "hge_nodual":
        return HGEMARL(hidden=256, cdim=96, edim=96, pdim=128, dual=False, use_belief=True)
    if arm == "hge_nobelief":
        return HGEMARL(hidden=256, cdim=96, edim=96, pdim=128, dual=True, use_belief=False)
    raise ValueError(arm)


def compute_gae_real(fl_arr, rew_arr, val_arr, live_arr, dual: bool):
    T, M = live_arr.shape
    ga = np.zeros((T, M, 2), dtype=np.float32)
    nextval = np.zeros((M, 2), dtype=np.float32)
    nextfl = np.full((M,), -1, dtype=np.int32)
    carry = np.zeros((M, 2), dtype=np.float32)
    for t in range(T - 1, -1, -1):
        live = live_arr[t]
        fl = fl_arr[t]
        if dual:
            same = (fl == nextfl).astype(np.float32)
            diff = 1.0 - same
            u = rew_arr[t] + 0.99 * same * nextval[:, 0] - val_arr[t, :, 0] + 0.96 * same * carry[:, 0]
            v = (nextval[:, 1] + diff * nextval[:, 0]) - val_arr[t, :, 1] + 0.88 * (carry[:, 1] + diff * carry[:, 0])
            carry[:, 0], carry[:, 1] = u, v
        else:
            carry[:, 0] = rew_arr[t] + 0.99 * nextval[:, 0] - val_arr[t, :, 0] + 0.95 * carry[:, 0]
            carry[:, 1] = 0.0
        carry[~live] = 0.0
        ga[t] = carry
        nextval = val_arr[t] * live[:, None]
        nextfl = np.where(live, fl, -1)

    ret = ga + val_arr
    if dual:
        a0, a1 = ga[:, :, 0], ga[:, :, 1]
        m0, s0 = a0[live_arr].mean(), a0[live_arr].std() + 1e-6
        m1, s1 = a1[live_arr].mean(), a1[live_arr].std() + 1e-6
        adv = ((a0 - m0) / s0 + 0.75 * (a1 - m1) / s1) / math.sqrt(1.0 + 0.75 ** 2)
    else:
        a0 = ga[:, :, 0]
        adv = (a0 - a0[live_arr].mean()) / (a0[live_arr].std() + 1e-6)
    return adv.astype(np.float32), ret.astype(np.float32)


@torch.inference_mode()
def collect_rollout_real(net, world, first_key: int, device):
    n = world.n
    obs, priv, seat, fl = world.reset(first_key, ctrl_mask=15)
    T_CAP = 260
    S = 4 * n
    obs_buf = np.zeros((T_CAP, S, 320), dtype=np.float32)
    priv_buf = np.zeros((T_CAP, S, 80), dtype=np.float32)
    act_buf = np.zeros((T_CAP, S), dtype=np.int64)
    lp_buf = np.zeros((T_CAP, S), dtype=np.float32)
    val_buf = np.zeros((T_CAP, S, 2), dtype=np.float32)
    cf_buf = np.zeros((T_CAP, S), dtype=np.float32)
    rew_buf = np.zeros((T_CAP, S), dtype=np.float32)
    fl_buf = np.zeros((T_CAP, S), dtype=np.int32)
    live_buf = np.zeros((T_CAP, S), dtype=bool)
    step_ptr = np.zeros((n, 4), dtype=np.int32)
    pending_rew = np.zeros((n, 4), dtype=np.float32)

    h_pool = net.init_hidden(S, device).squeeze(0) if net.is_rnn else None

    for _ in range(1100):
        active = seat >= 0
        if not active.any(): break
        rows = np.where(active)[0]
        seats = seat[rows]
        slots = 4 * rows + seats

        obs_t = torch.as_tensor(obs[rows], device=device).unsqueeze(0)
        priv_t = torch.as_tensor(priv[rows], device=device).unsqueeze(0)
        if h_pool is not None:
            idx_t = torch.as_tensor(slots, device=device, dtype=torch.long)
            h_in = h_pool.index_select(0, idx_t).unsqueeze(0)
        else:
            h_in = None

        logits, v, h_out, _, _, cf_adv = net(obs_t, priv_t, h_in)
        lp = F.log_softmax(logits[0], dim=-1)
        a_t = (lp - torch.empty_like(lp).exponential_().log()).argmax(-1)
        a_lp = lp.gather(1, a_t.unsqueeze(1)).squeeze(1)
        if h_pool is not None:
            h_pool.index_copy_(0, idx_t, h_out.squeeze(0))

        a_np = a_t.cpu().numpy()
        ptrs = step_ptr[rows, seats]
        assert ptrs.max() < T_CAP, f"T_CAP exceeded: {ptrs.max()}"
        obs_buf[ptrs, slots] = obs[rows]
        priv_buf[ptrs, slots] = priv[rows]
        act_buf[ptrs, slots] = a_np
        lp_buf[ptrs, slots] = a_lp.cpu().numpy()
        val_buf[ptrs, slots] = v[0].cpu().numpy()
        if cf_adv is not None:
            cf_buf[ptrs, slots] = cf_adv[0].gather(1, a_t.unsqueeze(1)).squeeze(1).cpu().numpy()
        fl_buf[ptrs, slots] = fl[rows]
        live_buf[ptrs, slots] = True

        pend = pending_rew[rows, seats]
        if (pend != 0.0).any():
            rew_buf[ptrs, slots] += pend / 10.0
            pending_rew[rows, seats] = 0.0
        step_ptr[rows, seats] = ptrs + 1

        full_a = np.full(n, 28, dtype=np.int32)
        full_a[rows] = a_np.astype(np.int32)
        obs, priv, seat, fl, rew4, done = world.step(full_a)

        nz_r, nz_s = np.where(rew4 != 0.0)
        if len(nz_r) > 0:
            hs = step_ptr[nz_r, nz_s] > 0
            if hs.any():
                r1, s1 = nz_r[hs], nz_s[hs]
                rew_buf[step_ptr[r1, s1] - 1, 4 * r1 + s1] += rew4[r1, s1] / 10.0
            if (~hs).any():
                r0, s0 = nz_r[~hs], nz_s[~hs]
                pending_rew[r0, s0] += rew4[r0, s0]

        if done.all(): break

    assert done.all()
    st = world.stats()
    flat_ptr = step_ptr.reshape(-1)
    kept = np.where(flat_ptr > 0)[0]
    T_max = int(flat_ptr[kept].max())
    obs_k = obs_buf[:T_max, kept]; priv_k = priv_buf[:T_max, kept]; act_k = act_buf[:T_max, kept]
    lp_k = lp_buf[:T_max, kept]; val_k = val_buf[:T_max, kept]; cf_k = cf_buf[:T_max, kept]
    rew_k = rew_buf[:T_max, kept]; fl_k = fl_buf[:T_max, kept]; live_k = live_buf[:T_max, kept]

    # Strict reward conservation check!
    rec_tot = rew_k.sum(axis=0, dtype=np.float64) * 10.0
    exp_tot = st[kept // 4, kept % 4].astype(np.float64)
    assert np.max(np.abs(rec_tot - exp_tot)) < 1e-3, f"Reward mismatch: {np.max(np.abs(rec_tot - exp_tot))}"

    adv_k, ret_k = compute_gae_real(fl_k, rew_k, val_k, live_k, net.dual)
    if net.is_coma:
        cf_act = cf_k[live_k]
        if cf_act.std() > 1e-4:
            cf_norm = (cf_k - cf_act.mean()) / (cf_act.std() + 1e-6)
            adv_k = (0.5 * adv_k + 0.5 * cf_norm).astype(np.float32)

    batch = tuple(torch.as_tensor(u, device=device) for u in (obs_k, priv_k, act_k, lp_k, live_k, adv_k, ret_k))
    return batch, st


@torch.inference_mode()
def evaluate_real(net, first_key: int, n: int, device):
    w = env.StS2RealBatch(n)
    obs, priv, seat, fl = w.reset(first_key, ctrl_mask=15)
    h_pool = net.init_hidden(4 * n, device).squeeze(0) if net.is_rnn else None
    bld_hits = np.zeros(8, dtype=np.float64)
    bld_cnts = np.zeros(8, dtype=np.float64)

    for _ in range(1100):
        active = seat >= 0
        if not active.any(): break
        rows = np.where(active)[0]
        slots = 4 * rows + seat[rows]
        obs_t = torch.as_tensor(obs[rows], device=device).unsqueeze(0)
        if h_pool is not None:
            idx_t = torch.as_tensor(slots, device=device, dtype=torch.long)
            h_in = h_pool.index_select(0, idx_t).unsqueeze(0)
        else:
            h_in = None
        logits, _, h_out, _, _, _ = net(obs_t, None, h_in)
        a_np = logits[0].argmax(-1).cpu().numpy().astype(np.int32)
        if h_pool is not None:
            h_pool.index_copy_(0, idx_t, h_out.squeeze(0))
            if getattr(net, "use_belief", False):
                hp = h_out.squeeze(0)[:, net.hidden:].reshape(-1, 3, net.pdim)
                hp = net.relational_partners(hp.unsqueeze(0))[0]
                rel_oh = obs_t[0, :, 59:65].unsqueeze(1).expand(-1, 3, 6)
                bl = net.belief_head(torch.cat([hp, rel_oh], dim=-1))
                pred_b = bl[..., 0:4].argmax(-1).cpu().numpy()
                true_b = priv[rows, 20:80].reshape(-1, 3, 20)[:, :, 0:4].argmax(-1)
                fl_r = fl[rows]
                for f in range(8):
                    m = (fl_r == f)
                    if m.any():
                        bld_hits[f] += (pred_b[m] == true_b[m]).sum()
                        bld_cnts[f] += m.sum() * 3
        full_a = np.full(n, 28, dtype=np.int32)
        full_a[rows] = a_np
        obs, priv, seat, fl, _, done = w.step(full_a)
        if done.all(): break
    assert done.all()
    st = w.stats()
    b_acc = [round(float(bld_hits[f] / max(1.0, bld_cnts[f])), 3) for f in (0, 2, 4, 7)]
    return st, b_acc


def train_one(arm: str, si: int, steps: int, n_env: int, out_dir: Path, device, smoke: bool = False):
    seed = SEEDS[si]
    torch.manual_seed(seed); np.random.seed(seed)
    net = build_net(arm).to(device)
    lr_max = 8e-4 if arm.startswith("hge") else 1.0e-3
    lr_min = 6e-5
    opt = torch.optim.AdamW(net.parameters(), lr=lr_max, eps=1e-5, weight_decay=1e-4)
    world = env.StS2RealBatch(n_env)
    t0 = time.monotonic()
    total_steps = 3 if smoke else steps
    M = 4 * n_env
    mb_sz = max(32, M // 8)
    curve = []

    for k in range(total_steps):
        if k < 10 and not smoke:
            lr = lr_max * (k + 1) / 10.0
        else:
            frac = max(0.0, (k - 10) / max(1, total_steps - 11))
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))
        frac_all = k / max(1, total_steps - 1)
        ent_coef = 0.022 * (1.0 - frac_all) + 0.002 * frac_all
        # Annealed belief weight: 0.25 early -> 0.04 late (eliminates late policy-gradient interference!)
        b_weight = 0.25 * max(0.16, 1.0 - 0.84 * min(1.0, frac_all / 0.6))
        for pg in opt.param_groups: pg["lr"] = lr

        batch, _ = collect_rollout_real(net, world, 6000000 + si * 1000000 + k * n_env, device)
        obs_b, priv_b, act_b, olp_b, live_b, adv_b, ret_b = batch

        for _ in range(3):
            perm = torch.randperm(M, device=device)
            ep_kls = []
            for idx in perm.split(mb_sz):
                x, pr, a, olp, m_b, adv, ret = [u.index_select(1, idx) for u in (obs_b, priv_b, act_b, olp_b, live_b, adv_b, ret_b)]
                m = m_b.float()
                logits, v, _, aux_pred, q_cur, _ = net(x, pr, None)
                lp = F.log_softmax(logits, dim=-1)
                nlp = lp.gather(-1, a.unsqueeze(-1)).squeeze(-1)
                delta = nlp - olp
                ratio = delta.exp()
                pl = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
                ent = -(lp.exp() * lp.clamp(min=-100.0)).sum(-1)
                vl = ((v[..., 0] - ret[..., 0]) ** 2) + (0.20 * (v[..., 1] - ret[..., 1]) ** 2 if net.dual else 0.0)
                den = m.sum().clamp(min=1.0)
                loss = ((pl + 0.25 * vl - ent_coef * ent) * m).sum() / den

                if q_cur is not None:
                    qt = q_cur.gather(-1, a.unsqueeze(-1)).squeeze(-1)
                    loss = loss + 0.12 * (((qt - ret[..., 0]) ** 2) * m).sum() / den
                if net.is_liam and aux_pred is not None:
                    rec_l = ((aux_pred - pr[..., 20:80]) ** 2).mean(-1)
                    loss = loss + 0.20 * (rec_l * m).sum() / den
                elif getattr(net, "use_belief", False) and aux_pred is not None:
                    T_, B_ = x.shape[0], x.shape[1]
                    pp = pr[..., 20:80].reshape(T_, B_, 3, 20)
                    bld_tgt = pp[..., 0:4].argmax(-1)
                    per_tgt = pp[..., 4:8].argmax(-1)
                    bld_ce = F.cross_entropy(aux_pred[..., 0:4].reshape(-1, 4), bld_tgt.reshape(-1), reduction="none").reshape(T_, B_, 3).mean(-1)
                    per_ce = F.cross_entropy(aux_pred[..., 4:8].reshape(-1, 4), per_tgt.reshape(-1), reduction="none").reshape(T_, B_, 3).mean(-1)
                    deck_mse = ((torch.sigmoid(aux_pred[..., 8:12]) - pp[..., 11:15]) ** 2).mean((-1, -2))
                    rm_bce = F.binary_cross_entropy_with_logits(aux_pred[..., 12], pp[..., 19], reduction="none").mean(-1)
                    loss = loss + b_weight * ((bld_ce + 0.5 * per_ce + deck_mse + 0.5 * rm_bce) * m).sum() / den

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.8)
                opt.step()
                with torch.no_grad():
                    ep_kls.append((((ratio - 1.0 - delta) * m).sum() / den).item())
            if ep_kls and (sum(ep_kls) / len(ep_kls)) > 0.018:
                break

        if smoke or (k + 1) in (50, 100, 150, 200, 250, 300, total_steps):
            st_ev, b_acc = evaluate_real(net, 9500000, 512 if smoke else 2048, device)
            sc = float(st_ev[:, :4].mean())
            clr = float(st_ev[:, 5].mean() * 100.0)
            curve.append({"step": k + 1, "score": round(sc, 2), "clr": round(clr, 1)})
            print(f"[{arm:13s} s{si} {k+1:3d}/{total_steps}] EVAL={sc:5.2f} | fl={st_ev[:,4].mean():.2f}/8 | "
                  f"clr={clr:5.1f}% | rel_m={st_ev[:,6].mean()*100:4.1f}% ally_sm={st_ev[:,7].mean():.1f} "
                  f"cov={st_ev[:,9].mean():.1f} chn={st_ev[:,10].mean():.1f} skip={st_ev[:,11].mean():.1f} | "
                  f"bld_acc={b_acc} ({time.monotonic()-t0:.1f}s)", flush=True)

    if not smoke:
        torch.save({"arm": arm, "seed_idx": si, "state_dict": net.state_dict()}, out_dir / f"{arm}-s{si}.pt")
    return {"arm": arm, "seed_idx": si, "final": curve[-1], "curve": curve}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--n_env", type=int, default=256)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="runs/real_v1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    env.set_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(__file__).resolve().parents[1] / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    res = [train_one(args.arm, si, args.steps, args.n_env, out_dir, device, smoke=args.smoke) for si in args.seeds]
    if not args.smoke:
        (out_dir / f"summary_{args.arm}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
