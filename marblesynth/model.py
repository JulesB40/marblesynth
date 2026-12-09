"""
MarbleSynth-60M: Physics-Manifold Score-to-Contraption Transformer (~60.6M params).

Key architectural innovation (Physics-Manifold Autoregressive Rollout):
  Instead of predicting unconstrained world coordinates (bx, by) — where millimeter
  errors compound chaotically across chained bounces — the decoder couples exact
  Newtonian parabolic kinematics with learned long-horizon bounce control:
    - Step 0: Predict emitter (x0, y0, vx0, vy0) from bidirectional score encoding.
    - Step k: Propagate marble analytically under gravity to exact target arrival state
              (hx_k, hy_k, vx_in_k, vy_in_k). Feed both the placed-obstacle history
              and exact incoming state into the causal cross-attention decoder to predict
              the intrinsic bounce manifold (theta_k, e_k, s_frac_k).
    - Bar center (bx_k, by_k) is reconstructed analytically so the marble is guaranteed
      to strike bar k at the exact target millisecond, while the Transformer solves
      long-horizon spatial planning, viewport containment, and obstacle avoidance!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .physics import (
    COLLISION_RADIUS,
    GRAVITY_Y,
    MAX_RESTITUTION,
    MIN_RESTITUTION,
    WORLD_X_MAX,
    WORLD_X_MIN,
    WORLD_Y_MAX,
    WORLD_Y_MIN,
    ScoreEvent,
    pitch_to_half_length,
)

# Value bounds for hybrid bin+residual tokenization
EMITTER_BOUNDS: List[Tuple[float, float]] = [
    (-5.2, 5.2),   # x0
    (0.5, 4.8),    # y0
    (-5.0, 5.0),   # vx0
    (-3.5, 4.0),   # vy0
]

MANIFOLD_BOUNDS: List[Tuple[float, float]] = [
    (-0.5 * math.pi, 0.5 * math.pi),         # theta in [-pi/2, pi/2]
    (MIN_RESTITUTION, MAX_RESTITUTION),      # restitution e in [0.45, 1.18]
    (-0.45, 0.45),                           # normalized tangent offset s / half_length
]


@dataclass
class MarbleSynthConfig:
    d_model: int = 640
    n_heads: int = 10
    n_enc_layers: int = 5
    n_dec_layers: int = 5
    d_ff: int = 1728
    max_notes: int = 24
    n_bins: int = 128
    dropout: float = 0.12
    pitch_vocab: int = 128
    mode: str = "manifold"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.drop(F.silu(self.w1(x)) * self.w3(x)))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool = False,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, Sq, D = q.shape
        Sk = k.shape[1]
        qh = self.q_proj(q).view(B, Sq, self.n_heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(k).view(B, Sk, self.n_heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(v).view(B, Sk, self.n_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        use_causal = is_causal and (key_padding_mask is None)
        if key_padding_mask is not None:
            pad_mask = key_padding_mask[:, None, None, :]
            if is_causal:
                causal = torch.tril(torch.ones(Sq, Sk, device=q.device, dtype=torch.bool))[None, None, :, :]
                attn_mask = pad_mask & causal
            else:
                attn_mask = pad_mask.expand(B, 1, Sq, Sk)

        out = F.scaled_dot_product_attention(
            qh, kh, vh,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=use_causal,
        )
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, Sq, D))


class EncoderLayer(nn.Module):
    def __init__(self, cfg: MarbleSynthConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop(self.attn(h, h, h, is_causal=False, key_padding_mask=valid_mask))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, cfg: MarbleSynthConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm2 = RMSNorm(cfg.d_model)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm3 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        enc_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop(self.self_attn(h, h, h, is_causal=True))
        h = self.norm2(x)
        x = x + self.drop(self.cross_attn(h, enc_out, enc_out, is_causal=False, key_padding_mask=enc_valid_mask))
        x = x + self.drop(self.ffn(self.norm3(x)))
        return x


class FourierScalarEncoder(nn.Module):
    """Encodes a vector of C continuous scalars with multi-scale sin/cos Fourier features."""

    def __init__(self, n_scalars: int, d_out: int, n_freqs: int = 12) -> None:
        super().__init__()
        freqs = torch.exp(torch.linspace(0.0, math.log(24.0), n_freqs)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        in_dim = n_scalars * (1 + 2 * n_freqs)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_out),
            nn.SiLU(),
            nn.Linear(d_out, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = x.unsqueeze(-1) * self.freqs
        feats = torch.cat([x.unsqueeze(-1), torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.proj(feats.flatten(-2))


class HybridContinuousHead(nn.Module):
    """128-bin categorical distribution + continuous sub-bin residual offset."""

    def __init__(self, d_model: int, bounds: List[Tuple[float, float]], n_bins: int = 128) -> None:
        super().__init__()
        self.n_params = len(bounds)
        self.n_bins = n_bins
        lows = torch.tensor([b[0] for b in bounds], dtype=torch.float32)
        highs = torch.tensor([b[1] for b in bounds], dtype=torch.float32)
        self.register_buffer("lows", lows)
        self.register_buffer("highs", highs)
        self.register_buffer("widths", (highs - lows) / float(n_bins))

        self.logits_proj = nn.Linear(d_model, self.n_params * n_bins)
        self.offset_proj = nn.Linear(d_model, self.n_params * n_bins)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        lead = h.shape[:-1]
        logits = self.logits_proj(h).view(*lead, self.n_params, self.n_bins)
        offsets = 0.5 * torch.tanh(self.offset_proj(h).view(*lead, self.n_params, self.n_bins))
        return logits, offsets

    def quantize_targets(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        norm = (y - self.lows) / (self.highs - self.lows)
        scaled = norm.clamp(0.0, 1.0 - 1e-6) * self.n_bins
        bin_idx = scaled.floor().long().clamp(0, self.n_bins - 1)
        center = bin_idx.float() + 0.5
        offset = (scaled - center).clamp(-0.5, 0.5)
        return bin_idx, offset

    def loss(
        self,
        logits: torch.Tensor,
        offsets: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bin_idx, target_off = self.quantize_targets(targets)
        ce_per = F.cross_entropy(
            logits.reshape(-1, self.n_bins),
            bin_idx.reshape(-1),
            reduction="none",
            label_smoothing=0.03,
        ).view(*targets.shape)
        pred_off = offsets.gather(-1, bin_idx.unsqueeze(-1)).squeeze(-1)
        off_per = F.smooth_l1_loss(pred_off, target_off, reduction="none", beta=0.1)

        if mask is not None:
            m = mask.unsqueeze(-1).float()
            denom = m.sum() * self.n_params + 1e-6
            return (ce_per * m).sum() / denom, (off_per * m).sum() / denom
        return ce_per.mean(), off_per.mean()

    @torch.no_grad()
    def sample(
        self,
        logits: torch.Tensor,
        offsets: torch.Tensor,
        temperature: float = 0.85,
        top_p: float = 0.90,
    ) -> torch.Tensor:
        if temperature <= 1e-4:
            bin_idx = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            if top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cum_probs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                sorted_probs = sorted_probs / (sorted_probs.sum(dim=-1, keepdim=True) + 1e-8)
                sampled_pos = torch.multinomial(sorted_probs.reshape(-1, self.n_bins), 1).view(*logits.shape[:-1], 1)
                bin_idx = sorted_idx.gather(-1, sampled_pos).squeeze(-1)
            else:
                bin_idx = torch.multinomial(probs.reshape(-1, self.n_bins), 1).view(*logits.shape[:-1])

        chosen_off = offsets.gather(-1, bin_idx.unsqueeze(-1)).squeeze(-1)
        values = self.lows + (bin_idx.float() + 0.5 + chosen_off) * self.widths
        return values.clamp(self.lows, self.highs)


def apply_manifold_bounce(
    hx: torch.Tensor,
    hy: torch.Tensor,
    vx_in: torch.Tensor,
    vy_in: torch.Tensor,
    theta: torch.Tensor,
    e: torch.Tensor,
    s_frac: torch.Tensor,
    half_len: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact Newtonian kinematics map from (incoming marble state, intrinsic bounce manifold)
    to (bar center bx, by, outgoing departure pos px_out, py_out, outgoing vel vx_out, vy_out).
    """
    ux = torch.cos(theta)
    uy = torch.sin(theta)
    nx_bar = -uy
    ny_bar = ux

    dot_in = vx_in * nx_bar + vy_in * ny_bar
    flip = dot_in >= 0.0
    fnx = torch.where(flip, -nx_bar, nx_bar)
    fny = torch.where(flip, -ny_bar, ny_bar)
    vn = dot_in.abs()

    s_off = s_frac * half_len
    bx = hx - COLLISION_RADIUS * fnx - s_off * ux
    by = hy - COLLISION_RADIUS * fny - s_off * uy

    px_out = hx + 1e-4 * fnx
    py_out = hy + 1e-4 * fny
    vx_out = vx_in + (1.0 + e) * vn * fnx
    vy_out = vy_in + (1.0 + e) * vn * fny
    return bx, by, px_out, py_out, vx_out, vy_out


class MarbleSynth60M(nn.Module):
    """
    Physics-Manifold Autoregressive Score-to-Contraption Transformer (~60.6M params).
    """

    def __init__(self, cfg: Optional[MarbleSynthConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or MarbleSynthConfig()
        D = self.cfg.d_model

        # Encoder: full melody sequence (with future lookahead!)
        # score_cont: [t/10, dt_in, dt_next, half_length]
        self.score_cont_enc = FourierScalarEncoder(4, D, n_freqs=12)
        self.pitch_emb = nn.Embedding(self.cfg.pitch_vocab, D)
        self.enc_pos_emb = nn.Embedding(self.cfg.max_notes, D)
        self.enc_norm_in = RMSNorm(D)

        self.encoder = nn.ModuleList([EncoderLayer(self.cfg) for _ in range(self.cfg.n_enc_layers)])
        self.enc_norm_out = RMSNorm(D)

        # Decoder:
        #   step 0: BOS + global_ctx -> emitter [x0, y0, vx0, vy0]
        #   step k (1..K): prev placed bar geom [bx/6, by/5, theta/pi, e]
        #                  + exact incoming marble state [hx/6, hy/5, vx_in/10, vy_in/10]
        #                  + aligned enc_out[k-1]
        #                  -> intrinsic bounce manifold [theta, e, s_frac]
        self.bos_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.prev_bar_enc = FourierScalarEncoder(4, D, n_freqs=8)
        self.state_in_enc = FourierScalarEncoder(4, D, n_freqs=10)
        self.dec_pos_emb = nn.Embedding(self.cfg.max_notes + 2, D)
        self.dec_norm_in = RMSNorm(D)

        self.decoder = nn.ModuleList([DecoderLayer(self.cfg) for _ in range(self.cfg.n_dec_layers)])
        self.dec_norm_out = RMSNorm(D)

        self.emitter_head = HybridContinuousHead(D, EMITTER_BOUNDS, n_bins=self.cfg.n_bins)
        self.manifold_head = HybridContinuousHead(D, MANIFOLD_BOUNDS, n_bins=self.cfg.n_bins)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_score(
        self,
        score_cont: torch.Tensor,
        score_pitch: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        K = score_cont.shape[1]
        pos = torch.arange(K, device=score_cont.device)
        x = (
            self.score_cont_enc(score_cont)
            + self.pitch_emb(score_pitch.clamp(0, self.cfg.pitch_vocab - 1))
            + self.enc_pos_emb(pos)
        )
        x = self.enc_norm_in(x)
        for layer in self.encoder:
            x = layer(x, valid_mask=valid_mask)
        return self.enc_norm_out(x)

    def forward(
        self,
        score_cont: torch.Tensor,      # (B, K, 4): [t/10, dt_in, dt_next, half_len]
        score_pitch: torch.Tensor,     # (B, K)
        valid_mask: torch.Tensor,      # (B, K) bool
        target_emitter: torch.Tensor,  # (B, 4): [x0, y0, vx0, vy0]
        target_bars: torch.Tensor,     # (B, K, 4): [bx, by, theta, e]
        incoming_state: torch.Tensor,  # (B, K, 4): [hx, hy, vx_in, vy_in]
        target_manifold: torch.Tensor, # (B, K, 3): [theta, e, s_frac]
    ) -> Dict[str, torch.Tensor]:
        B, K, _ = score_cont.shape
        device = score_cont.device

        enc_out = self.encode_score(score_cont, score_pitch, valid_mask)
        m_f = valid_mask.unsqueeze(-1).float()
        global_ctx = (enc_out * m_f).sum(dim=1, keepdim=True) / (m_f.sum(dim=1, keepdim=True) + 1e-6)

        tok0 = self.bos_token.expand(B, 1, -1) + global_ctx

        # Normalize previous obstacle geometry (emitter at step 1, prev placed bar at steps 2..K)
        em_norm = torch.stack([
            target_emitter[:, 0] / 6.0,
            target_emitter[:, 1] / 5.0,
            target_emitter[:, 2] / 6.0,
            target_emitter[:, 3] / 6.0,
        ], dim=-1).unsqueeze(1)

        if K > 1:
            pb = target_bars[:, :-1, :]
            pb_norm = torch.stack([
                pb[:, :, 0] / 6.0,
                pb[:, :, 1] / 5.0,
                pb[:, :, 2] / math.pi,
                pb[:, :, 3],
            ], dim=-1)
            prev_geom_norm = torch.cat([em_norm, pb_norm], dim=1)
        else:
            prev_geom_norm = em_norm

        st_norm = torch.stack([
            incoming_state[:, :, 0] / 6.0,
            incoming_state[:, :, 1] / 5.0,
            incoming_state[:, :, 2] / 10.0,
            incoming_state[:, :, 3] / 10.0,
        ], dim=-1)

        bar_step_toks = self.prev_bar_enc(prev_geom_norm) + self.state_in_enc(st_norm) + enc_out
        dec_in = torch.cat([tok0, bar_step_toks], dim=1)

        pos = torch.arange(K + 1, device=device)
        x = self.dec_norm_in(dec_in + self.dec_pos_emb(pos))
        for layer in self.decoder:
            x = layer(x, enc_out, enc_valid_mask=valid_mask)
        x = self.dec_norm_out(x)

        em_logits, em_off = self.emitter_head(x[:, 0, :])
        mf_logits, mf_off = self.manifold_head(x[:, 1:, :])

        em_ce, em_off_loss = self.emitter_head.loss(em_logits, em_off, target_emitter)
        mf_ce, mf_off_loss = self.manifold_head.loss(mf_logits, mf_off, target_manifold, mask=valid_mask)

        total_loss = (mf_ce + 0.30 * em_ce) + 2.0 * (mf_off_loss + 0.30 * em_off_loss)
        return {
            "loss": total_loss,
            "em_ce": em_ce,
            "bar_ce": mf_ce,
            "em_off": em_off_loss,
            "bar_off": mf_off_loss,
        }

    @torch.no_grad()
    def generate(
        self,
        score_events: List[ScoreEvent],
        num_candidates: int = 16,
        temperature: float = 0.85,
        top_p: float = 0.90,
        device: Optional[torch.device] = None,
        physics_guided: bool = True,
        micro_samples: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Physics-Manifold Autoregressive Rollout (with optional GPU Physics-Constrained Decoding):
          At every step k, propagates the marble under exact Newtonian gravity to exact
          target time t_k, feeds the exact arrival state into MarbleSynth-60M, samples
          from the model's learned (theta_k, e_k, s_frac_k) distribution, and (when
          physics_guided=True) selects the highest-feasibility neural proposal that
          stays in-bounds and avoids overlapping/clipping previously placed bars & arcs!
        """
        self.eval()
        dev = device or next(self.parameters()).device
        K = len(score_events)
        assert 1 <= K <= self.cfg.max_notes, f"Expected 1..{self.cfg.max_notes} notes, got {K}"

        t_list = [ev.time for ev in score_events]
        t_emit = max(0.0, t_list[0] - 0.35)
        dts = []
        prev_t = t_emit
        for ev in score_events:
            dts.append(max(0.05, ev.time - prev_t))
            prev_t = ev.time

        score_cont = torch.zeros(1, K, 4, device=dev, dtype=torch.float32)
        score_pitch = torch.zeros(1, K, device=dev, dtype=torch.long)
        half_lens = torch.zeros(1, K, device=dev, dtype=torch.float32)

        for k, ev in enumerate(score_events):
            dt_in = dts[k]
            dt_next = dts[k + 1] if (k + 1 < K) else 0.0
            hl = pitch_to_half_length(ev.pitch)
            score_cont[0, k] = torch.tensor([(ev.time - t_emit) / 10.0, dt_in, dt_next, hl], device=dev)
            score_pitch[0, k] = ev.pitch
            half_lens[0, k] = hl

        valid_mask = torch.ones(1, K, device=dev, dtype=torch.bool)
        B = num_candidates
        score_cont_b = score_cont.expand(B, -1, -1)
        score_pitch_b = score_pitch.expand(B, -1)
        valid_mask_b = valid_mask.expand(B, -1)
        half_lens_b = half_lens.expand(B, -1).clone()

        enc_out = self.encode_score(score_cont_b, score_pitch_b, valid_mask_b)
        global_ctx = enc_out.mean(dim=1, keepdim=True)

        # Step 0: predict emitter
        dec_tokens = [self.bos_token.expand(B, 1, -1) + global_ctx]
        pos0 = torch.zeros(1, device=dev, dtype=torch.long)
        x = self.dec_norm_in(dec_tokens[0] + self.dec_pos_emb(pos0))
        for layer in self.decoder:
            x = layer(x, enc_out, enc_valid_mask=valid_mask_b)
        x = self.dec_norm_out(x)

        em_logits, em_off = self.emitter_head(x[:, 0, :])
        em_pred = self.emitter_head.sample(em_logits, em_off, temperature=temperature, top_p=top_p)
        if B > 1:
            em_pred[0] = self.emitter_head.sample(em_logits[:1], em_off[:1], temperature=0.0)[0]

        # Initialize exact live marble state from predicted emitter
        px = em_pred[:, 0].clone()
        py = em_pred[:, 1].clone()
        vx = em_pred[:, 2].clone()
        vy = em_pred[:, 3].clone()

        prev_geom_norm = torch.stack([px / 6.0, py / 5.0, vx / 6.0, vy / 6.0], dim=-1)
        bars_pred = torch.zeros(B, K, 4, device=dev, dtype=torch.float32)

        # Track sampled past arc points on GPU for fast vectorized clearance checks: list of (B, 5, 2)
        past_arc_pts: List[torch.Tensor] = []
        alphas = torch.tensor([0.12, 0.32, 0.52, 0.72, 0.90], device=dev, dtype=torch.float32).view(1, 5)
        alphas_out = torch.tensor([0.12, 0.32, 0.55, 0.78, 0.94], device=dev, dtype=torch.float32).view(1, 1, 5)

        for k in range(K):
            dt = dts[k]
            dt_next = dts[k + 1] if (k + 1 < K) else None

            # Record incoming arc points for FUTURE bars to avoid
            dt_s = dt * alphas
            ax = px.unsqueeze(1) + vx.unsqueeze(1) * dt_s
            ay = py.unsqueeze(1) + vy.unsqueeze(1) * dt_s + 0.5 * GRAVITY_Y * dt_s * dt_s
            cur_arc = torch.stack([ax, ay], dim=-1)  # (B, 5, 2)

            # Exact Newtonian parabolic flight to target time t_k
            hx = px + vx * dt
            hy = py + vy * dt + 0.5 * GRAVITY_Y * dt * dt
            vx_in = vx
            vy_in = vy + GRAVITY_Y * dt

            st_norm = torch.stack([hx / 6.0, hy / 5.0, vx_in / 10.0, vy_in / 10.0], dim=-1)
            step_tok = (
                self.prev_bar_enc(prev_geom_norm).unsqueeze(1)
                + self.state_in_enc(st_norm).unsqueeze(1)
                + enc_out[:, k : k + 1, :]
            )
            dec_tokens.append(step_tok)

            seq = torch.cat(dec_tokens, dim=1)
            pos = torch.arange(seq.shape[1], device=dev)
            h = self.dec_norm_in(seq + self.dec_pos_emb(pos))
            for layer in self.decoder:
                h = layer(h, enc_out, enc_valid_mask=valid_mask_b)
            h = self.dec_norm_out(h)

            mf_logits, mf_off = self.manifold_head(h[:, -1, :])

            if not physics_guided or micro_samples <= 1:
                mf_k = self.manifold_head.sample(mf_logits, mf_off, temperature=temperature, top_p=top_p)
                if B > 1:
                    mf_k[0] = self.manifold_head.sample(mf_logits[:1], mf_off[:1], temperature=0.0)[0]
                theta_k, e_k, s_frac_k = mf_k[:, 0], mf_k[:, 1], mf_k[:, 2]
                bx, by, px, py, vx, vy = apply_manifold_bounce(
                    hx, hy, vx_in, vy_in, theta_k, e_k, s_frac_k, half_lens_b[:, k]
                )
                past_arc_pts.append(cur_arc)
            else:
                # Physics-Constrained SMC Decoding: draw M=48 micro-samples from MarbleSynth-60M's
                # own learned logits, score physical feasibility in parallel on GPU, and resample
                # any dead beams from healthy surviving beams!
                M = max(micro_samples, 48)
                logits_m = mf_logits.unsqueeze(1).expand(B, M, -1, -1)
                off_m = mf_off.unsqueeze(1).expand(B, M, -1, -1)
                mf_m = self.manifold_head.sample(logits_m, off_m, temperature=max(0.95, temperature), top_p=0.97)
                mf_greedy = self.manifold_head.sample(mf_logits, mf_off, temperature=0.0)
                mf_m[:, 0, :] = mf_greedy

                th_m = mf_m[:, :, 0]
                e_m = mf_m[:, :, 1]
                sf_m = mf_m[:, :, 2]
                hl_m = half_lens_b[:, k : k + 1].expand(B, M)

                bx_m, by_m, pxo_m, pyo_m, vxo_m, vyo_m = apply_manifold_bounce(
                    hx.unsqueeze(1), hy.unsqueeze(1), vx_in.unsqueeze(1), vy_in.unsqueeze(1),
                    th_m, e_m, sf_m, hl_m,
                )

                ux_m = torch.cos(th_m)
                uy_m = torch.sin(th_m)
                vn_m = (vx_in.unsqueeze(1) * (-uy_m) + vy_in.unsqueeze(1) * ux_m).abs()

                pen = torch.zeros(B, M, device=dev, dtype=torch.float32)
                # 1. Non-grazing bounce
                pen = pen + 20.0 * torch.relu(0.85 - vn_m).pow(2)
                # 2. Bar center inside stage
                pen = pen + 30.0 * (torch.relu(bx_m.abs() - (WORLD_X_MAX - 0.60)).pow(2) + torch.relu(by_m.abs() - (WORLD_Y_MAX - 0.60)).pow(2))

                # 3. Next landing point & apex inside stage + healthy hop distance
                if dt_next is not None:
                    nhx = pxo_m + vxo_m * dt_next
                    nhy = pyo_m + vyo_m * dt_next + 0.5 * GRAVITY_Y * dt_next * dt_next
                    pen = pen + 35.0 * (torch.relu(nhx.abs() - (WORLD_X_MAX - 0.80)).pow(2) + torch.relu(nhy.abs() - (WORLD_Y_MAX - 0.80)).pow(2))
                    t_ap = torch.clamp(-vyo_m / GRAVITY_Y, 0.0, dt_next)
                    y_ap = pyo_m + vyo_m * t_ap + 0.5 * GRAVITY_Y * t_ap * t_ap
                    pen = pen + 20.0 * torch.relu(y_ap - (WORLD_Y_MAX + 0.25)).pow(2)
                    hop = torch.sqrt((nhx - hx.unsqueeze(1)).pow(2) + (nhy - hy.unsqueeze(1)).pow(2) + 1e-6)
                    pen = pen + 25.0 * torch.relu(0.48 - hop).pow(2)

                # 4. Clearance against all previously placed bars 0..k-1
                if k > 0:
                    prev_b = bars_pred[:, :k, :]
                    prev_hl = half_lens_b[:, :k]
                    pbx = prev_b[:, :, 0].unsqueeze(1)
                    pby = prev_b[:, :, 1].unsqueeze(1)
                    pux = torch.cos(prev_b[:, :, 2]).unsqueeze(1)
                    puy = torch.sin(prev_b[:, :, 2]).unsqueeze(1)
                    phl = prev_hl.unsqueeze(1)

                    # 4a. 5 sample points along candidate bar vs all prev bars
                    for end_s in (-1.0, -0.5, 0.0, 0.5, 1.0):
                        cpx = (bx_m + end_s * hl_m * ux_m).unsqueeze(2)
                        cpy = (by_m + end_s * hl_m * uy_m).unsqueeze(2)
                        rx = cpx - pbx
                        ry = cpy - pby
                        s_proj = (rx * pux + ry * puy).clamp(-phl, phl)
                        d = torch.sqrt((rx - s_proj * pux).pow(2) + (ry - s_proj * puy).pow(2) + 1e-8)
                        pen = pen + 60.0 * torch.relu(0.26 - d).pow(2).sum(dim=2)

                    # 4b. Outgoing arc points vs all prev bars
                    if dt_next is not None:
                        dt_o = dt_next * alphas_out
                        ox = pxo_m.unsqueeze(2) + vxo_m.unsqueeze(2) * dt_o
                        oy = pyo_m.unsqueeze(2) + vyo_m.unsqueeze(2) * dt_o + 0.5 * GRAVITY_Y * dt_o * dt_o
                        rx = ox.unsqueeze(3) - pbx.unsqueeze(2)
                        ry = oy.unsqueeze(3) - pby.unsqueeze(2)
                        s_proj = (rx * pux.unsqueeze(2) + ry * puy.unsqueeze(2)).clamp(-phl.unsqueeze(2), phl.unsqueeze(2))
                        d = torch.sqrt((rx - s_proj * pux.unsqueeze(2)).pow(2) + (ry - s_proj * puy.unsqueeze(2)).pow(2) + 1e-8)
                        pen = pen + 80.0 * torch.relu(COLLISION_RADIUS + 0.12 - d).pow(2).sum(dim=(2, 3))
                    else:
                        # Final bar: clear exit for 0.4s so marble doesn't clip an earlier bar!
                        dt_exit = 0.40 * alphas_out
                        ox = pxo_m.unsqueeze(2) + vxo_m.unsqueeze(2) * dt_exit
                        oy = pyo_m.unsqueeze(2) + vyo_m.unsqueeze(2) * dt_exit + 0.5 * GRAVITY_Y * dt_exit * dt_exit
                        rx = ox.unsqueeze(3) - pbx.unsqueeze(2)
                        ry = oy.unsqueeze(3) - pby.unsqueeze(2)
                        s_proj = (rx * pux.unsqueeze(2) + ry * puy.unsqueeze(2)).clamp(-phl.unsqueeze(2), phl.unsqueeze(2))
                        d = torch.sqrt((rx - s_proj * pux.unsqueeze(2)).pow(2) + (ry - s_proj * puy.unsqueeze(2)).pow(2) + 1e-8)
                        pen = pen + 80.0 * torch.relu(COLLISION_RADIUS + 0.12 - d).pow(2).sum(dim=(2, 3))

                # 5. Strictly PREVIOUS arcs (0..k-1, NOT the current arrival arc!) vs candidate bar
                if past_arc_pts:
                    all_past = torch.cat(past_arc_pts, dim=1)  # (B, P_prev, 2)
                    rx = all_past[:, None, :, 0] - bx_m.unsqueeze(2)
                    ry = all_past[:, None, :, 1] - by_m.unsqueeze(2)
                    s_proj = (rx * ux_m.unsqueeze(2) + ry * uy_m.unsqueeze(2)).clamp(-hl_m.unsqueeze(2), hl_m.unsqueeze(2))
                    d_past = torch.sqrt((rx - s_proj * ux_m.unsqueeze(2)).pow(2) + (ry - s_proj * uy_m.unsqueeze(2)).pow(2) + 1e-8)
                    pen = pen + 80.0 * torch.relu(COLLISION_RADIUS + 0.12 - d_past).pow(2).sum(dim=2)

                # Also check first half of current incoming arc (avoid placing bar backwards into arrival path)
                early_cur = cur_arc[:, :3, :]  # [0.12, 0.32, 0.52]*dt
                rx_c = early_cur[:, None, :, 0] - bx_m.unsqueeze(2)
                ry_c = early_cur[:, None, :, 1] - by_m.unsqueeze(2)
                sc = (rx_c * ux_m.unsqueeze(2) + ry_c * uy_m.unsqueeze(2)).clamp(-hl_m.unsqueeze(2), hl_m.unsqueeze(2))
                dc = torch.sqrt((rx_c - sc * ux_m.unsqueeze(2)).pow(2) + (ry_c - sc * uy_m.unsqueeze(2)).pow(2) + 1e-8)
                pen = pen + 60.0 * torch.relu(COLLISION_RADIUS + 0.06 - dc).pow(2).sum(dim=2)

                best_pen, best_idx = pen.min(dim=1)  # (B,)
                b_arange = torch.arange(B, device=dev)
                theta_k = th_m[b_arange, best_idx]
                e_k = e_m[b_arange, best_idx]
                bx = bx_m[b_arange, best_idx]
                by = by_m[b_arange, best_idx]
                px = pxo_m[b_arange, best_idx]
                py = pyo_m[b_arange, best_idx]
                vx = vxo_m[b_arange, best_idx]
                vy = vyo_m[b_arange, best_idx]

                past_arc_pts.append(cur_arc)

                # SMC Particle Resampling: replace dead beams (pen > 0.5) with healthy surviving beams!
                healthy = best_pen < 0.05
                if healthy.any() and (~healthy).any() and B > 1:
                    good_ids = torch.where(healthy)[0]
                    bad_ids = torch.where(~healthy)[0]
                    src_ids = good_ids[torch.randint(0, good_ids.numel(), (bad_ids.numel(),), device=dev)]
                    em_pred[bad_ids] = em_pred[src_ids]
                    bars_pred[bad_ids] = bars_pred[src_ids]
                    bx[bad_ids] = bx[src_ids]
                    by[bad_ids] = by[src_ids]
                    theta_k[bad_ids] = theta_k[src_ids]
                    e_k[bad_ids] = e_k[src_ids]
                    px[bad_ids] = px[src_ids]
                    py[bad_ids] = py[src_ids]
                    vx[bad_ids] = vx[src_ids]
                    vy[bad_ids] = vy[src_ids]
                    for ti in range(len(dec_tokens)):
                        dec_tokens[ti][bad_ids] = dec_tokens[ti][src_ids]
                    for ai in range(len(past_arc_pts)):
                        past_arc_pts[ai][bad_ids] = past_arc_pts[ai][src_ids]

            bars_pred[:, k, 0] = bx
            bars_pred[:, k, 1] = by
            bars_pred[:, k, 2] = theta_k
            bars_pred[:, k, 3] = e_k

            prev_geom_norm = torch.stack([bx / 6.0, by / 5.0, theta_k / math.pi, e_k], dim=-1)

        return em_pred, bars_pred, half_lens_b
