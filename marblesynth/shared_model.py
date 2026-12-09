"""
SharedBarSynth-42M: Inverse Shared-Bar Contraption Transformer (~42M params).

Given an N-note melody mapped to U unique pitch slots (U in 3..7, N up to 20),
predicts the global spatial layout of ONLY U shared physical bars + 1 emitter so
a single Newtonian marble revisits the SAME bars repeatedly to play the melody!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .model import (
    EMITTER_BOUNDS,
    DecoderLayer,
    EncoderLayer,
    FourierScalarEncoder,
    HybridContinuousHead,
    MarbleSynthConfig,
    RMSNorm,
)
from .physics import (
    MAX_RESTITUTION,
    MIN_RESTITUTION,
    WORLD_X_MAX,
    WORLD_X_MIN,
    WORLD_Y_MAX,
    WORLD_Y_MIN,
)

SHARED_BAR_BOUNDS: List[Tuple[float, float]] = [
    (WORLD_X_MIN + 0.5, WORLD_X_MAX - 0.5),  # bx in [-6.0, 6.0]
    (WORLD_Y_MIN + 0.5, WORLD_Y_MAX - 0.5),  # by in [-4.7, 4.7]
    (-0.5 * math.pi, 0.5 * math.pi),         # theta in [-pi/2, pi/2]
    (MIN_RESTITUTION, MAX_RESTITUTION),      # e in [0.45, 1.18]
]


@dataclass
class SharedBarConfig:
    d_model: int = 576
    n_heads: int = 9
    n_enc_layers: int = 5
    n_dec_layers: int = 5
    d_ff: int = 1536
    max_notes: int = 20
    max_bars: int = 8
    n_bins: int = 128
    dropout: float = 0.12

    def to_layer_cfg(self) -> MarbleSynthConfig:
        return MarbleSynthConfig(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_enc_layers=self.n_enc_layers,
            n_dec_layers=self.n_dec_layers,
            d_ff=self.d_ff,
            max_notes=self.max_notes,
            n_bins=self.n_bins,
            dropout=self.dropout,
        )


class SharedBarSynth42M(nn.Module):
    """
    Encoder: full N-note sequence with exact (t, dt_in, dt_next, half_len) + slot_id embedding.
    Decoder (length U + 1):
      step 0: BOS + global_score_ctx -> Emitter [x0, y0, vx0, vy0]
      step u (1..U): prev placed bar + slot_u pooled score context (avg over all notes that hit bar u!)
                     + bar_u half-length -> Bar u [bx, by, theta, e]
    """

    def __init__(self, cfg: Optional[SharedBarConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or SharedBarConfig()
        lcfg = self.cfg.to_layer_cfg()
        D = self.cfg.d_model

        # Score Encoder
        self.note_cont_enc = FourierScalarEncoder(4, D, n_freqs=12)
        self.slot_emb = nn.Embedding(self.cfg.max_bars + 1, D)
        self.note_pos_emb = nn.Embedding(self.cfg.max_notes, D)
        self.enc_norm_in = RMSNorm(D)
        self.encoder = nn.ModuleList([EncoderLayer(lcfg) for _ in range(self.cfg.n_enc_layers)])
        self.enc_norm_out = RMSNorm(D)

        # Shared-Bar Decoder
        self.bos_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.prev_geom_enc = FourierScalarEncoder(4, D, n_freqs=10)
        self.bar_hl_enc = FourierScalarEncoder(1, D, n_freqs=8)
        self.dec_slot_emb = nn.Embedding(self.cfg.max_bars + 2, D)
        self.dec_norm_in = RMSNorm(D)
        self.decoder = nn.ModuleList([DecoderLayer(lcfg) for _ in range(self.cfg.n_dec_layers)])
        self.dec_norm_out = RMSNorm(D)

        self.emitter_head = HybridContinuousHead(D, EMITTER_BOUNDS, n_bins=self.cfg.n_bins)
        self.bar_head = HybridContinuousHead(D, SHARED_BAR_BOUNDS, n_bins=self.cfg.n_bins)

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

    def encode_and_pool_slots(
        self,
        note_cont: torch.Tensor,   # (B, N, 4): [t/10, dt_in, dt_next, half_len]
        note_slots: torch.Tensor,  # (B, N) Long in 0..U-1
        note_mask: torch.Tensor,   # (B, N) bool
        U: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = note_cont.shape
        pos = torch.arange(N, device=note_cont.device)
        x = (
            self.note_cont_enc(note_cont)
            + self.slot_emb(note_slots.clamp(0, self.cfg.max_bars))
            + self.note_pos_emb(pos)
        )
        x = self.enc_norm_in(x)
        for layer in self.encoder:
            x = layer(x, valid_mask=note_mask)
        enc_out = self.enc_norm_out(x)

        m_f = note_mask.unsqueeze(-1).float()
        global_ctx = (enc_out * m_f).sum(dim=1, keepdim=True) / (m_f.sum(dim=1, keepdim=True) + 1e-6)

        # Pool encoder states per unique bar slot u = 0..U-1 so bar u explicitly aggregates
        # ALL bounces (past, middle, future) that must strike bar u!
        slot_ctx = torch.zeros(B, U, self.cfg.d_model, device=enc_out.device, dtype=enc_out.dtype)
        for u in range(U):
            u_mask = ((note_slots == u) & note_mask).unsqueeze(-1).to(enc_out.dtype)
            slot_ctx[:, u, :] = (enc_out * u_mask).sum(dim=1) / (u_mask.sum(dim=1) + 1e-6)

        return enc_out, global_ctx, slot_ctx

    def forward(
        self,
        note_cont: torch.Tensor,       # (B, N, 4)
        note_slots: torch.Tensor,      # (B, N)
        note_mask: torch.Tensor,       # (B, N) bool
        bar_hl: torch.Tensor,          # (B, U)
        bar_mask: torch.Tensor,        # (B, U) bool
        target_emitter: torch.Tensor,  # (B, 4)
        target_bars: torch.Tensor,     # (B, U, 4)
    ) -> Dict[str, torch.Tensor]:
        B, U, _ = target_bars.shape
        device = target_bars.device

        enc_out, global_ctx, slot_ctx = self.encode_and_pool_slots(note_cont, note_slots, note_mask, U)

        tok0 = self.bos_token.expand(B, 1, -1) + global_ctx

        em_norm = torch.stack([
            target_emitter[:, 0] / 6.0,
            target_emitter[:, 1] / 5.0,
            target_emitter[:, 2] / 6.0,
            target_emitter[:, 3] / 6.0,
        ], dim=-1).unsqueeze(1)

        if U > 1:
            pb = target_bars[:, :-1, :]
            pb_norm = torch.stack([
                pb[:, :, 0] / 6.0,
                pb[:, :, 1] / 5.0,
                pb[:, :, 2] / math.pi,
                pb[:, :, 3],
            ], dim=-1)
            prev_geom = torch.cat([em_norm, pb_norm], dim=1)
        else:
            prev_geom = em_norm

        bar_step_toks = (
            self.prev_geom_enc(prev_geom)
            + self.bar_hl_enc(bar_hl.unsqueeze(-1))
            + slot_ctx
        )
        dec_in = torch.cat([tok0, bar_step_toks], dim=1)  # (B, U+1, D)
        pos = torch.arange(U + 1, device=device)
        x = self.dec_norm_in(dec_in + self.dec_slot_emb(pos))
        for layer in self.decoder:
            x = layer(x, enc_out, enc_valid_mask=note_mask)
        x = self.dec_norm_out(x)

        em_logits, em_off = self.emitter_head(x[:, 0, :])
        bar_logits, bar_off = self.bar_head(x[:, 1:, :])

        em_ce, em_off_loss = self.emitter_head.loss(em_logits, em_off, target_emitter)
        bar_ce, bar_off_loss = self.bar_head.loss(bar_logits, bar_off, target_bars, mask=bar_mask)

        total_loss = (bar_ce + 0.35 * em_ce) + 2.0 * (bar_off_loss + 0.35 * em_off_loss)
        return {
            "loss": total_loss,
            "em_ce": em_ce,
            "bar_ce": bar_ce,
            "em_off": em_off_loss,
            "bar_off": bar_off_loss,
        }

    @torch.no_grad()
    def generate(
        self,
        note_times: List[float],
        slot_ids: List[int],
        slot_hls: List[float],
        num_candidates: int = 48,
        temperature: float = 0.92,
        top_p: float = 0.92,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Autoregressively generates `num_candidates` diverse shared-bar contraption proposals
        (emitters: (B, 4), shared_bars: (B, U, 4)) in ~25 ms on GPU!
        """
        self.eval()
        dev = device or next(self.parameters()).device
        N = len(note_times)
        U = len(slot_hls)
        assert 1 <= N <= self.cfg.max_notes and 1 <= U <= self.cfg.max_bars

        t_emit = max(0.0, note_times[0] - 0.35)
        dts = []
        prev_t = t_emit
        for t in note_times:
            dts.append(max(0.05, t - prev_t))
            prev_t = t

        note_cont = torch.zeros(1, N, 4, device=dev, dtype=torch.float32)
        for k in range(N):
            dt_next = dts[k + 1] if (k + 1 < N) else 0.0
            note_cont[0, k] = torch.tensor(
                [(note_times[k] - t_emit) / 10.0, dts[k], dt_next, slot_hls[slot_ids[k]]],
                device=dev,
            )

        note_slots = torch.tensor([slot_ids], device=dev, dtype=torch.long)
        note_mask = torch.ones(1, N, device=dev, dtype=torch.bool)
        bar_hl = torch.tensor([slot_hls], device=dev, dtype=torch.float32)

        B = num_candidates
        enc_out, global_ctx, slot_ctx = self.encode_and_pool_slots(
            note_cont.expand(B, -1, -1),
            note_slots.expand(B, -1),
            note_mask.expand(B, -1),
            U,
        )
        bar_hl_b = bar_hl.expand(B, -1)
        note_mask_b = note_mask.expand(B, -1)

        # Step 0: Emitter
        dec_tokens = [self.bos_token.expand(B, 1, -1) + global_ctx]
        pos0 = torch.zeros(1, device=dev, dtype=torch.long)
        x = self.dec_norm_in(dec_tokens[0] + self.dec_slot_emb(pos0))
        for layer in self.decoder:
            x = layer(x, enc_out, enc_valid_mask=note_mask_b)
        x = self.dec_norm_out(x)

        em_logits, em_off = self.emitter_head(x[:, 0, :])
        em_pred = self.emitter_head.sample(em_logits, em_off, temperature=temperature, top_p=top_p)
        if B > 1:
            em_pred[0] = self.emitter_head.sample(em_logits[:1], em_off[:1], temperature=0.0)[0]

        prev_geom = torch.stack([
            em_pred[:, 0] / 6.0,
            em_pred[:, 1] / 5.0,
            em_pred[:, 2] / 6.0,
            em_pred[:, 3] / 6.0,
        ], dim=-1)

        bars_pred = torch.zeros(B, U, 4, device=dev, dtype=torch.float32)

        for u in range(U):
            step_tok = (
                self.prev_geom_enc(prev_geom).unsqueeze(1)
                + self.bar_hl_enc(bar_hl_b[:, u : u + 1].unsqueeze(-1))
                + slot_ctx[:, u : u + 1, :]
            )
            dec_tokens.append(step_tok)
            seq = torch.cat(dec_tokens, dim=1)
            pos = torch.arange(seq.shape[1], device=dev)
            h = self.dec_norm_in(seq + self.dec_slot_emb(pos))
            for layer in self.decoder:
                h = layer(h, enc_out, enc_valid_mask=note_mask_b)
            h = self.dec_norm_out(h)

            b_logits, b_off = self.bar_head(h[:, -1, :])
            b_u = self.bar_head.sample(b_logits, b_off, temperature=temperature, top_p=top_p)
            if B > 1:
                b_u[0] = self.bar_head.sample(b_logits[:1], b_off[:1], temperature=0.0)[0]

            bars_pred[:, u, :] = b_u
            prev_geom = torch.stack([
                b_u[:, 0] / 6.0,
                b_u[:, 1] / 5.0,
                b_u[:, 2] / math.pi,
                b_u[:, 3],
            ], dim=-1)

        return em_pred, bars_pred
