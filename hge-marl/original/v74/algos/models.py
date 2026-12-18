import torch
import torch.nn as nn
import torch.nn.functional as F

SELF_ACTION_IDX = [0, 1, 2, 3, 10, 11, 12]
# Relative teammate j in {0, 1, 2} -> light aid (4+j), gift (7+j), heavy aid (13+j)


def strip_basic_prior(obs: torch.Tensor) -> torch.Tensor:
    """Zero out obs[..., 16:32] (basic rule suggestion) for pure end-to-end neural RL."""
    x = obs.clone()
    x[..., 16:32] = 0.0
    return x


def init_head(layer: nn.Linear, scale: float = 0.01):
    with torch.no_grad():
        layer.weight.mul_(scale)
        layer.bias.zero_()


class BaselineMARL(nn.Module):
    """Strong IPPO (MLP), Recurrent-IPPO (GRU), and MAPPO (CTDE GRU + Privileged Critic)."""
    def __init__(self, arch: str, hidden: int = 256):
        super().__init__()
        assert arch in ("ippo", "rippo", "mappo")
        self.arch = arch
        self.is_rnn = arch in ("rippo", "mappo")
        self.is_ctde = arch == "mappo"
        self.dual = False
        self.use_belief = False
        self.hidden = hidden

        self.enc = nn.Sequential(
            nn.Linear(192, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        if self.is_rnn:
            self.gru = nn.GRU(hidden, hidden)
        else:
            self.mlp2 = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
            )
        self.actor = nn.Linear(hidden, 16)
        init_head(self.actor, 0.01)

        if self.is_ctde:
            self.priv_enc = nn.Sequential(
                nn.Linear(56, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
            )
            self.critic = nn.Sequential(
                nn.Linear(hidden + 128, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, 2),
            )
        else:
            self.critic = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, 2),
            )

    def init_hidden(self, batch_size: int, device: torch.device):
        if not self.is_rnn:
            return None
        return torch.zeros(1, batch_size, self.hidden, device=device)

    def forward(self, obs: torch.Tensor, priv: torch.Tensor = None, h=None):
        """
        obs:  (T, B, 192)
        priv: (T, B, 56) or None (during execution only actor is needed)
        h:    (1, B, H) or None
        """
        x = strip_basic_prior(obs)
        z = self.enc(x)
        if self.is_rnn:
            z, h_out = self.gru(z, h)
        else:
            z = self.mlp2(z)
            h_out = None

        logits = self.actor(z)
        legal = obs[..., :16] > 0.5
        logits = logits.masked_fill(~legal, -1e9)

        if priv is not None or not self.is_ctde:
            if self.is_ctde:
                c_in = torch.cat([z, self.priv_enc(priv)], dim=-1)
            else:
                c_in = z
            v_raw = self.critic(c_in)
            left = 9.0 - (obs[..., 67] * 9.0).round()
            v = torch.stack([v_raw[..., 0] + 0.8 * (left + 1.0), v_raw[..., 1] * 0.0], dim=-1)
        else:
            v = None

        return logits, v, h_out, None


class DHPBModel(nn.Module):
    """
    Dual-Horizon Privileged-Belief MARL (DH-PB-MARL):
      - Zero basic-rule prior (pure end-to-end neural RL)
      - Equivariant Per-Partner Slot-GRU + Self-GRU + Multi-Head Cross-Attention
      - Factorized Equivariant Action Head (shared recipient scorer for aid/gift/heavy-aid)
      - Privileged-Aligned Partner Belief Head (training-only auxiliary supervision on
        teammates private preferences, hidden 10-game deck build, and current hand)
      - CTDE Dual-Horizon Centralized Critic (present-game V_cur + future-games V_fut)
    """
    def __init__(self, hidden: int = 256, partner_dim: int = 128, dual: bool = True, use_belief: bool = True):
        super().__init__()
        self.arch = "dhpb"
        self.is_rnn = True
        self.is_ctde = True
        self.dual = dual
        self.use_belief = use_belief
        self.hidden = hidden
        self.partner_dim = partner_dim

        # Self features: legal(16) + dmg/kill(32) + global/self(24) + my_state(14) + my_hist(12) = 98
        self.self_enc = nn.Sequential(
            nn.Linear(98, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.self_gru = nn.GRU(hidden, hidden)

        # Shared partner entity encoder: state(14) + public_history(12) = 26
        self.partner_enc = nn.Sequential(
            nn.Linear(26, partner_dim),
            nn.LayerNorm(partner_dim),
            nn.SiLU(),
            nn.Linear(partner_dim, partner_dim),
            nn.LayerNorm(partner_dim),
            nn.SiLU(),
        )
        self.partner_gru = nn.GRU(partner_dim, partner_dim)

        # Cross-attention: self queries 3 partner belief tokens
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(partner_dim * 2, hidden)
        self.v_proj = nn.Linear(partner_dim * 2, hidden)
        self.attn_out = nn.Linear(hidden, hidden)
        self.attn_norm = nn.LayerNorm(hidden)
        self.num_heads = 4
        self.head_dim = hidden // self.num_heads

        # Factorized equivariant action heads
        self.self_act_head = nn.Linear(hidden, 7)
        self.partner_act_head = nn.Sequential(
            nn.Linear(hidden + partner_dim + 26, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 3),  # [light_aid, gift, heavy_aid]
        )
        init_head(self.self_act_head, 0.01)
        init_head(self.partner_act_head[-1], 0.01)

        # Training-only privileged-aligned partner belief head:
        # predicts Pref[0..3] (4 logits -> softmax), slow(1), build(1), deal(3) = 9 dims
        self.belief_head = nn.Sequential(
            nn.Linear(partner_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 9),
        )

        # Training-only CTDE Dual-Horizon Critic
        self.priv_enc = nn.Sequential(
            nn.Linear(56, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden + partner_dim * 2 + 128, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def init_hidden(self, batch_size: int, device: torch.device):
        # Pack (h_self: [1, B, H], h_partners: [1, B, 3, P]) into a single tensor [1, B, H + 3*P]
        total = self.hidden + 3 * self.partner_dim
        return torch.zeros(1, batch_size, total, device=device)

    def _split_obs(self, obs: torch.Tensor):
        # Strictly excludes obs[..., 16:32] (basic rule suggestion)
        self_feat = torch.cat([
            obs[..., 0:16],
            obs[..., 32:88],
            obs[..., 88:102],
            obs[..., 144:156],
        ], dim=-1)  # (..., 98)

        T, B, _ = obs.shape
        p_state = obs[..., 102:144].reshape(T, B, 3, 14)
        p_hist = obs[..., 156:192].reshape(T, B, 3, 12)
        p_feat = torch.cat([p_state, p_hist], dim=-1)  # (T, B, 3, 26)
        return self_feat, p_feat

    def forward(self, obs: torch.Tensor, priv: torch.Tensor = None, h=None):
        """
        obs:  (T, B, 192)
        priv: (T, B, 56) or None
        h:    (1, B, H + 3*P) or None
        """
        T, B, _ = obs.shape
        self_feat, p_feat = self._split_obs(obs)

        if h is not None:
            h_self_in = h[..., :self.hidden].contiguous()
            h_p_in = h[..., self.hidden:].reshape(1, B * 3, self.partner_dim).contiguous()
        else:
            h_self_in = None
            h_p_in = None

        # 1. Self recurrent stream
        se = self.self_enc(self_feat)
        h_self, h_self_out = self.self_gru(se, h_self_in)  # (T, B, H)

        # 2. Equivariant partner slot recurrent stream
        pe = self.partner_enc(p_feat)  # (T, B, 3, P)
        pe_flat = pe.reshape(T, B * 3, self.partner_dim)
        hp_flat, hp_out = self.partner_gru(pe_flat, h_p_in)
        hp = hp_flat.reshape(T, B, 3, self.partner_dim)  # (T, B, 3, P)

        # Pack next hidden state
        h_out = torch.cat([h_self_out, hp_out.reshape(1, B, 3 * self.partner_dim)], dim=-1)

        # 3. Multi-head cross-attention: self queries partner belief tokens
        p_tok = torch.cat([hp, pe], dim=-1)  # (T, B, 3, 2P)
        q = self.q_proj(h_self).reshape(T, B, 1, self.num_heads, self.head_dim).transpose(2, 3)  # (T,B,nh,1,hd)
        k = self.k_proj(p_tok).reshape(T, B, 3, self.num_heads, self.head_dim).transpose(2, 3)   # (T,B,nh,3,hd)
        v_a = self.v_proj(p_tok).reshape(T, B, 3, self.num_heads, self.head_dim).transpose(2, 3) # (T,B,nh,3,hd)
        attn_w = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)  # (T,B,nh,1,3)
        attn_w = F.softmax(attn_w, dim=-1)
        ctx = torch.matmul(attn_w, v_a).transpose(2, 3).reshape(T, B, self.hidden)
        z = self.attn_norm(h_self + self.attn_out(ctx))  # (T, B, H)

        # 4. Factorized equivariant action logits
        self_logits = self.self_act_head(z)  # (T, B, 7)
        p_act_in = torch.cat([z.unsqueeze(2).expand(T, B, 3, self.hidden), hp, p_feat], dim=-1)
        p_logits = self.partner_act_head(p_act_in)  # (T, B, 3, 3) -> [light, gift, heavy]
        light_l = p_logits[..., 0]   # (T, B, 3) -> actions 4, 5, 6
        gift_l = p_logits[..., 1]    # (T, B, 3) -> actions 7, 8, 9
        heavy_l = p_logits[..., 2]   # (T, B, 3) -> actions 13, 14, 15

        logits = torch.cat([
            self_logits[..., 0:4],   # 0, 1, 2, 3
            light_l,                 # 4, 5, 6
            gift_l,                  # 7, 8, 9
            self_logits[..., 4:7],   # 10, 11, 12
            heavy_l,                 # 13, 14, 15
        ], dim=-1)

        legal = obs[..., :16] > 0.5
        logits = logits.masked_fill(~legal, -1e9)

        # 5. Training-only heads (CTDE critic + partner belief predictions)
        if priv is not None:
            hp_mean = hp.mean(dim=2)
            hp_max = hp.max(dim=2).values
            c_in = torch.cat([z, hp_mean, hp_max, self.priv_enc(priv)], dim=-1)
            v_raw = self.critic(c_in)
            left = 9.0 - (obs[..., 67] * 9.0).round()
            if self.dual:
                v = torch.stack([
                    v_raw[..., 0] + 0.8,
                    (v_raw[..., 1] + 0.8 * left) * (left > 0).float(),
                ], dim=-1)
            else:
                v = torch.stack([v_raw[..., 0] + 0.8 * (left + 1.0), v_raw[..., 1] * 0.0], dim=-1)
            belief_pred = self.belief_head(hp) if self.use_belief else None  # (T, B, 3, 9)
        else:
            v = None
            belief_pred = None

        return logits, v, h_out, belief_pred


def build_model(arm: str) -> nn.Module:
    if arm in ("ippo", "rippo", "mappo"):
        return BaselineMARL(arm, hidden=256)
    if arm == "mappo_mix":
        return BaselineMARL("mappo", hidden=256)
    if arm in ("dhpb_4seat", "dhpb_mix"):
        return DHPBModel(hidden=256, partner_dim=128, dual=True, use_belief=True)
    if arm == "dhpb_nobelief":
        return DHPBModel(hidden=256, partner_dim=128, dual=True, use_belief=False)
    if arm == "dhpb_nodual":
        return DHPBModel(hidden=256, partner_dim=128, dual=False, use_belief=True)
    raise ValueError(f"Unknown arm: {arm}")
