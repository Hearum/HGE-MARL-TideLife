import torch
import torch.nn as nn
import torch.nn.functional as F


def strip_basic_prior(obs: torch.Tensor) -> torch.Tensor:
    x = obs.clone()
    x[..., 16:32] = 0.0
    return x


def init_head(layer: nn.Linear, scale: float = 0.01):
    with torch.no_grad():
        layer.weight.mul_(scale)
        layer.bias.zero_()


class CEBMARL(nn.Module):
    """
    Counterfactual Explicit-Belief Dual-Horizon MARL (CEB-MARL):
      1. Pure end-to-end neural RL (obs[..., 16:32] basic suggestion strictly excluded).
      2. Equivariant Per-Partner Slot-GRU + Self-GRU + Explicit Belief-Bottleneck Conditioning.
      3. Multi-Head Cross-Attention over belief-enriched partner tokens + Factorized Action Head.
      4. Training-only CTDE Dual-Horizon Dueling Critic:
           - V_cur (present game) + V_fut (future games) for Variance-Normalized Dual-Horizon GAE
           - Dueling Counterfactual Q_cur(s, priv, a) centered under current policy (COMA-style, zero extra rollouts)
    """
    def __init__(
        self,
        hidden: int = 256,
        partner_dim: int = 128,
        use_dual: bool = True,
        use_belief: bool = True,
        use_cfq: bool = True,
    ):
        super().__init__()
        self.arch = "ceb"
        self.is_rnn = True
        self.is_ctde = True
        self.dual = use_dual
        self.use_belief = use_belief
        self.use_cfq = use_cfq
        self.hidden = hidden
        self.partner_dim = partner_dim
        self.belief_dim = 10  # Pref[4], slow[1], build[1], deal[3], coop_tendency[1]

        # Self encoder (98 dims, strictly excludes obs[..., 16:32])
        self.self_enc = nn.Sequential(
            nn.Linear(98, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.self_gru = nn.GRU(hidden, hidden)

        # Equivariant partner encoder (26 dims per partner)
        self.partner_enc = nn.Sequential(
            nn.Linear(26, partner_dim),
            nn.LayerNorm(partner_dim),
            nn.SiLU(),
            nn.Linear(partner_dim, partner_dim),
            nn.LayerNorm(partner_dim),
            nn.SiLU(),
        )
        self.partner_gru = nn.GRU(partner_dim, partner_dim)

        # Explicit partner belief predictor (available at execution too, trained via privileged targets)
        self.belief_head = nn.Sequential(
            nn.Linear(partner_dim, 64),
            nn.SiLU(),
            nn.Linear(64, self.belief_dim),
        )

        # Belief-conditioned Cross-Attention
        tok_dim = partner_dim * 2 + self.belief_dim
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(tok_dim, hidden)
        self.v_proj = nn.Linear(tok_dim, hidden)
        self.attn_out = nn.Linear(hidden, hidden)
        self.attn_norm = nn.LayerNorm(hidden)
        self.num_heads = 4
        self.head_dim = hidden // self.num_heads

        # Factorized Equivariant Action Heads
        self.self_act_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 7),
        )
        self.partner_act_head = nn.Sequential(
            nn.Linear(hidden + partner_dim + 26 + self.belief_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 3),  # [light_aid, gift, heavy_aid]
        )
        init_head(self.self_act_head[-1], 0.01)
        init_head(self.partner_act_head[-1], 0.01)

        # Training-only CTDE Dual-Horizon + Dueling Counterfactual Q Critic
        self.priv_enc = nn.Sequential(
            nn.Linear(56, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        c_dim = hidden + partner_dim * 2 + 128
        self.critic_trunk = nn.Sequential(
            nn.Linear(c_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.v_head = nn.Linear(hidden, 2)     # [V_cur, V_fut]
        self.aq_head = nn.Linear(hidden, 16)   # Dueling per-action advantage for Q_cur
        init_head(self.aq_head, 0.01)

    def init_hidden(self, batch_size: int, device: torch.device):
        return torch.zeros(1, batch_size, self.hidden + 3 * self.partner_dim, device=device)

    def _split_obs(self, obs: torch.Tensor):
        self_feat = torch.cat([
            obs[..., 0:16],
            obs[..., 32:88],
            obs[..., 88:102],
            obs[..., 144:156],
        ], dim=-1)
        T, B, _ = obs.shape
        p_state = obs[..., 102:144].reshape(T, B, 3, 14)
        p_hist = obs[..., 156:192].reshape(T, B, 3, 12)
        p_feat = torch.cat([p_state, p_hist], dim=-1)
        return self_feat, p_feat

    def forward(self, obs: torch.Tensor, priv: torch.Tensor = None, h=None):
        T, B, _ = obs.shape
        self_feat, p_feat = self._split_obs(obs)

        if h is not None:
            h_self_in = h[..., :self.hidden].contiguous()
            h_p_in = h[..., self.hidden:].reshape(1, B * 3, self.partner_dim).contiguous()
        else:
            h_self_in = None
            h_p_in = None

        se = self.self_enc(self_feat)
        h_self, h_self_out = self.self_gru(se, h_self_in)

        pe = self.partner_enc(p_feat)
        hp_flat, hp_out = self.partner_gru(pe.reshape(T, B * 3, self.partner_dim), h_p_in)
        hp = hp_flat.reshape(T, B, 3, self.partner_dim)
        h_out = torch.cat([h_self_out, hp_out.reshape(1, B, 3 * self.partner_dim)], dim=-1)

        # Explicit structured belief bottleneck (stop-grad into actor to prevent gradient conflict!)
        belief_logits = self.belief_head(hp)  # (T, B, 3, 10)
        if self.use_belief:
            b_probs = torch.cat([
                F.softmax(belief_logits[..., 0:4], dim=-1),
                torch.sigmoid(belief_logits[..., 4:10]),
            ], dim=-1).detach()
        else:
            b_probs = torch.zeros_like(belief_logits)

        # Multi-head cross-attention over belief-enriched partner tokens
        p_tok = torch.cat([hp, pe, b_probs], dim=-1)
        q = self.q_proj(h_self).reshape(T, B, 1, self.num_heads, self.head_dim).transpose(2, 3)
        k = self.k_proj(p_tok).reshape(T, B, 3, self.num_heads, self.head_dim).transpose(2, 3)
        v_a = self.v_proj(p_tok).reshape(T, B, 3, self.num_heads, self.head_dim).transpose(2, 3)
        attn_w = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5), dim=-1)
        ctx = torch.matmul(attn_w, v_a).transpose(2, 3).reshape(T, B, self.hidden)
        z = self.attn_norm(h_self + self.attn_out(ctx))

        # Factorized equivariant logits
        self_logits = self.self_act_head(z)
        p_act_in = torch.cat([z.unsqueeze(2).expand(T, B, 3, self.hidden), hp, p_feat, b_probs], dim=-1)
        p_logits = self.partner_act_head(p_act_in)
        logits = torch.cat([
            self_logits[..., 0:4],
            p_logits[..., 0],
            p_logits[..., 1],
            self_logits[..., 4:7],
            p_logits[..., 2],
        ], dim=-1)
        legal = obs[..., :16] > 0.5
        logits = logits.masked_fill(~legal, -1e9)

        if priv is not None:
            hp_mean = hp.mean(dim=2)
            hp_max = hp.max(dim=2).values
            c_h = self.critic_trunk(torch.cat([z, hp_mean, hp_max, self.priv_enc(priv)], dim=-1))
            v_raw = self.v_head(c_h)
            left = 9.0 - (obs[..., 67] * 9.0).round()
            if self.dual:
                v = torch.stack([
                    v_raw[..., 0] + 0.8,
                    (v_raw[..., 1] + 0.8 * left) * (left > 0).float(),
                ], dim=-1)
            else:
                v = torch.stack([v_raw[..., 0] + 0.8 * (left + 1.0), v_raw[..., 1] * 0.0], dim=-1)

            # Dueling counterfactual Q_cur centered under current policy distribution
            if self.use_cfq:
                aq = self.aq_head(c_h)
                pi = F.softmax(logits.detach(), dim=-1)
                mean_aq = (pi * aq).sum(dim=-1, keepdim=True)
                cf_adv = (aq - mean_aq).masked_fill(~legal, 0.0)
                q_cur = v[..., 0:1] + cf_adv
            else:
                q_cur = None
                cf_adv = None
            return logits, v, h_out, belief_logits if self.use_belief else None, q_cur, cf_adv

        return logits, None, h_out, None, None, None


class SingleBaselineV2(nn.Module):
    """Strong GRU/MAPPO baseline with identical capacity and budget for strict V2 comparison."""
    def __init__(self, ctde: bool = True, hidden: int = 256):
        super().__init__()
        self.arch = "mappo_v2" if ctde else "rippo_v2"
        self.is_rnn = True
        self.is_ctde = ctde
        self.dual = False
        self.use_belief = False
        self.use_cfq = False
        self.hidden = hidden

        self.enc = nn.Sequential(
            nn.Linear(192, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden, hidden)
        self.actor = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 16),
        )
        init_head(self.actor[-1], 0.01)

        if ctde:
            self.priv_enc = nn.Sequential(nn.Linear(56, 128), nn.LayerNorm(128), nn.SiLU())
            c_in = hidden + 128
        else:
            c_in = hidden
        self.critic = nn.Sequential(
            nn.Linear(c_in, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def init_hidden(self, batch_size: int, device: torch.device):
        return torch.zeros(1, batch_size, self.hidden, device=device)

    def forward(self, obs: torch.Tensor, priv: torch.Tensor = None, h=None):
        x = strip_basic_prior(obs)
        z, h_out = self.gru(self.enc(x), h)
        logits = self.actor(z)
        legal = obs[..., :16] > 0.5
        logits = logits.masked_fill(~legal, -1e9)
        if priv is not None:
            c_in = torch.cat([z, self.priv_enc(priv)], dim=-1) if self.is_ctde else z
            v_raw = self.critic(c_in)
            left = 9.0 - (obs[..., 67] * 9.0).round()
            v = torch.stack([v_raw[..., 0] + 0.8 * (left + 1.0), v_raw[..., 1] * 0.0], dim=-1)
            return logits, v, h_out, None, None, None
        return logits, None, h_out, None, None, None


def build_model_v2(arm: str) -> nn.Module:
    if arm in ("ebmarl_gen", "ebmarl_single", "ebmarl_4seat", "ceb_general", "ceb_single", "ceb_4seat"):
        return CEBMARL(hidden=256, partner_dim=128, use_dual=True, use_belief=True, use_cfq=True)
    if arm in ("ebmarl_nobelief", "ebmarl_single_nobelief"):
        return CEBMARL(hidden=256, partner_dim=128, use_dual=True, use_belief=False, use_cfq=True)
    if arm == "ebmarl_single_nodual":
        return CEBMARL(hidden=256, partner_dim=128, use_dual=False, use_belief=True, use_cfq=True)
    if arm == "ebmarl_single_noq":
        return CEBMARL(hidden=256, partner_dim=128, use_dual=True, use_belief=True, use_cfq=False)
    if arm == "mappo_single":
        return SingleBaselineV2(ctde=True, hidden=256)
    if arm == "rippo_single":
        return SingleBaselineV2(ctde=False, hidden=256)
    raise ValueError(f"Unknown v2 arm: {arm}")
