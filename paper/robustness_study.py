"""
Physical Realizability, Manufacturing Tolerance Stress Test, Lyapunov Sensitivity,
and Domain-Randomized Robustness-Aware Differentiable GPU Polish (`RobustPolish`).

Physical Scale (Froude Gravitational Scaling, s = 0.10 tabletop scale: 1 world unit = 100 mm):
  - Marble diameter: 22 mm (standard glass/steel shooter marble, R_real = 11 mm)
  - Bar length:      60 - 128 mm (desktop glockenspiel / rosewood marimba keys)
  - Board footprint: ~400 x 350 mm (fits standard laser cutter / CNC / 3D printer)
  - Angle (deg) and restitution (%) tolerances are strictly scale-invariant.

Outputs:
  - paper/results/robustness.json
  - paper/results/fabrication_blueprint.svg (1:1 mm-scale laser-cut / 3D-print blueprint)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from marblesynth.fast_polish import CUDAGraphSharedPolisher
from marblesynth.midi_utils import BUILTIN_MELODIES
from marblesynth.physics import (
    COLLISION_RADIUS,
    GRAVITY_Y,
    MAX_RESTITUTION,
    MIN_RESTITUTION,
    SILENT_PITCH,
    WORLD_X_MAX,
    WORLD_X_MIN,
    WORLD_Y_MAX,
    WORLD_Y_MIN,
    Bar,
    Contraption,
    Emitter,
    ScoreEvent,
    simulate_ccd,
    verify_contraption_against_score,
)
from marblesynth.rl_pilot import MarblePilotConfig, MarblePilotRL, synthesize_with_rl_sync_beam
from marblesynth.shared_bar import shared_tensors_to_contraption
from marblesynth.shared_model import SharedBarConfig, SharedBarSynth42M

RESULTS_DIR = ROOT / "paper" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SCALE_MM_PER_UNIT = 100.0  # 1:10 tabletop scale: 1 world meter = 100 mm (22 mm marble)

# Realistic fabrication tolerance tiers (at 1:10 tabletop scale)
FAB_TIERS = [
    {"name": "CNC Machined",      "sigma_mm": 0.05, "sigma_deg": 0.02, "sigma_e_pct": 0.2, "sigma_em_mm": 0.05},
    {"name": "Laser-Cut Acrylic", "sigma_mm": 0.15, "sigma_deg": 0.08, "sigma_e_pct": 0.5, "sigma_em_mm": 0.15},
    {"name": "Fine 3D Print",     "sigma_mm": 0.30, "sigma_deg": 0.15, "sigma_e_pct": 1.0, "sigma_em_mm": 0.25},
    {"name": "Standard 3D Print", "sigma_mm": 0.50, "sigma_deg": 0.25, "sigma_e_pct": 1.5, "sigma_em_mm": 0.40},
    {"name": "Hand-Assembled",    "sigma_mm": 1.00, "sigma_deg": 0.50, "sigma_e_pct": 2.0, "sigma_em_mm": 0.80},
]


def perturb_contraption(
    c: Contraption,
    rng: np.random.Generator,
    sigma_mm: float,
    sigma_deg: float,
    sigma_e_pct: float,
    sigma_em_mm: float,
) -> Contraption:
    s_xy = sigma_mm / SCALE_MM_PER_UNIT
    s_em = sigma_em_mm / SCALE_MM_PER_UNIT
    s_th = math.radians(sigma_deg)
    s_e = sigma_e_pct / 100.0

    ems = [
        Emitter(
            x=e.x + float(rng.normal(0.0, s_em)),
            y=e.y + float(rng.normal(0.0, s_em)),
            vx=e.vx * (1.0 + float(rng.normal(0.0, s_e * 0.5))),
            vy=e.vy * (1.0 + float(rng.normal(0.0, s_e * 0.5))),
            t_emit=e.t_emit,
            voice=e.voice,
        )
        for e in c.emitters
    ]
    bars = [
        Bar(
            x=b.x + float(rng.normal(0.0, s_xy)),
            y=b.y + float(rng.normal(0.0, s_xy)),
            theta=b.theta + float(rng.normal(0.0, s_th)),
            restitution=max(0.20, min(1.30, b.restitution * (1.0 + float(rng.normal(0.0, s_e))))),
            pitch=b.pitch,
            half_length=b.half_length,
            voice=b.voice,
        )
        for b in c.bars
    ]
    return Contraption(emitters=ems, bars=bars, voice_isolated=c.voice_isolated)


def evaluate_fabrication_robustness(
    c: Contraption,
    target_score: List[ScoreEvent],
    tier: Dict,
    n_trials: int = 120,
    seed: int = 42,
    timing_tol_ms: float = 25.0,
) -> Dict:
    """
    Runs `n_trials` blind-CCD Monte-Carlo simulations of physically perturbed builds.
    Measures:
      - exact_seq_survival_pct: % of builds playing the exact pitch sequence with zero misses/extras
      - tight_timing_survival_pct: % of builds with exact sequence AND max timing drift <= timing_tol_ms
      - mean_correct_prefix: mean number of consecutive correct bounces before first pitch error/miss
      - mean_mae_ms_survived: mean timing MAE across exact-sequence survivors
    """
    rng = np.random.default_rng(seed)
    sim_end = max(s.time for s in target_score) + 0.18
    n_target = len(target_score)
    tgt_pitches = [s.pitch for s in target_score]
    tgt_times = [s.time for s in target_score]

    seq_ok = 0
    tight_ok = 0
    prefixes = []
    maes = []

    for _ in range(n_trials):
        cp = perturb_contraption(
            c, rng,
            sigma_mm=tier["sigma_mm"],
            sigma_deg=tier["sigma_deg"],
            sigma_e_pct=tier["sigma_e_pct"],
            sigma_em_mm=tier["sigma_em_mm"],
        )
        evs, _ = simulate_ccd(cp, t_end=sim_end, record_trajectories=False)
        mus = [e for e in evs if e.pitch != SILENT_PITCH]

        # Consecutive correct pitch prefix
        pref = 0
        for k in range(min(n_target, len(mus))):
            if mus[k].pitch == tgt_pitches[k]:
                pref += 1
            else:
                break
        prefixes.append(pref)

        if len(mus) == n_target and pref == n_target:
            seq_ok += 1
            errs_ms = [abs(mus[k].time - tgt_times[k]) * 1000.0 for k in range(n_target)]
            maes.append(float(np.mean(errs_ms)))
            if max(errs_ms) <= timing_tol_ms:
                tight_ok += 1

    return {
        "tier": tier["name"],
        "sigma_mm": tier["sigma_mm"],
        "sigma_deg": tier["sigma_deg"],
        "exact_seq_survival_pct": round(100.0 * seq_ok / n_trials, 1),
        "tight_timing_survival_pct": round(100.0 * tight_ok / n_trials, 1),
        "mean_correct_prefix": round(float(np.mean(prefixes)), 2),
        "n_target": n_target,
        "mean_mae_ms_survived": round(float(np.mean(maes)), 2) if maes else None,
    }


def estimate_lyapunov_exponent(c: Contraption, target_score: List[ScoreEvent], n_trials: int = 40) -> Dict:
    """
    Measures empirical per-bounce Lyapunov divergence rate:
      lambda = E[ log( ||delta_hit_{k+1}|| / ||delta_hit_k|| ) ]
    using tiny initial emitter perturbations (delta_0 = 1e-5 m) across valid bounces.
    """
    sim_end = max(s.time for s in target_score) + 0.16
    nom_evs, _ = simulate_ccd(c, t_end=sim_end, record_trajectories=False)
    nom_mus = [e for e in nom_evs if e.pitch != SILENT_PITCH]
    K = len(nom_mus)
    if K < 3:
        return {"lyapunov_per_bounce": None, "amplification_per_bounce": None, "n_bounces": K}

    rng = np.random.default_rng(1234)
    eps0 = 1e-5
    log_ratios = []
    drift_by_k: Dict[int, List[float]] = {k: [] for k in range(K)}

    for _ in range(n_trials):
        ems = [
            Emitter(
                x=e.x + float(rng.normal(0.0, eps0)),
                y=e.y + float(rng.normal(0.0, eps0)),
                vx=e.vx, vy=e.vy, t_emit=e.t_emit, voice=e.voice,
            )
            for e in c.emitters
        ]
        cp = Contraption(emitters=ems, bars=c.bars, voice_isolated=c.voice_isolated)
        pevs, _ = simulate_ccd(cp, t_end=sim_end, record_trajectories=False)
        pmus = [e for e in pevs if e.pitch != SILENT_PITCH]

        prev_d = None
        for k in range(min(K, len(pmus))):
            if pmus[k].bar_idx != nom_mus[k].bar_idx:
                break
            d = math.hypot(pmus[k].hit_x - nom_mus[k].hit_x, pmus[k].hit_y - nom_mus[k].hit_y)
            drift_by_k[k].append(d / eps0)
            if prev_d is not None and prev_d > 1e-9 and d > 1e-9:
                log_ratios.append(math.log(d / prev_d))
            prev_d = d

    lam = float(np.mean(log_ratios)) if log_ratios else 0.0
    amp = math.exp(lam)
    # Amplification curve at selected bounce indices
    curve = [
        {"bounce": k + 1, "mean_amp": round(float(np.mean(drift_by_k[k])), 2)}
        for k in range(min(K, 30))
        if drift_by_k[k]
    ]
    return {
        "n_bounces": K,
        "lyapunov_per_bounce": round(lam, 4),
        "amplification_per_bounce": round(amp, 3),
        "curve_first_30": curve,
    }


# =============================================================================
# NEW CONTRIBUTION: Domain-Randomized Robustness-Aware Differentiable GPU Polish
# =============================================================================

def robust_polish_shared_bars_gpu(
    em_init: torch.Tensor,         # (B, 4)
    ub_init: torch.Tensor,         # (B, U, 4)
    slots: torch.Tensor,           # (K,) long
    bar_hls: torch.Tensor,         # (U,) float
    target_times: torch.Tensor,    # (K,) float
    t_emit: float = 0.0,
    steps: int = 180,
    lr: float = 0.018,
    n_clones: int = 12,
    sigma_mm: float = 0.35,
    sigma_deg: float = 0.18,
    sigma_e_pct: float = 1.0,
    passive_only: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Domain-Randomized Differentiable Physics Optimizer:
      Optimizes expected timing accuracy, dead-center bar contact margin (|s| << L),
      and inter-clone sensitivity variance across M noisy fabrication clones per candidate!
    """
    dev = em_init.device
    B = em_init.shape[0]
    U = ub_init.shape[1]
    K = int(slots.shape[0])
    M = n_clones
    BM = B * M

    e_max = 0.94 if passive_only else (MAX_RESTITUTION - 0.02)
    em_p = em_init.detach().clone().requires_grad_(True)
    ub_p = ub_init.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([em_p, ub_p], lr=lr)

    s_xy = sigma_mm / SCALE_MM_PER_UNIT
    s_th = math.radians(sigma_deg)
    s_e = sigma_e_pct / 100.0

    hl_seq = bar_hls[slots].view(1, K)  # (1, K)
    tgt_t = target_times.view(1, K)
    g = torch.tensor(GRAVITY_Y, device=dev, dtype=torch.float32)
    R = torch.tensor(COLLISION_RADIUS, device=dev, dtype=torch.float32)
    alphas = torch.tensor([[0.18, 0.36, 0.54, 0.72, 0.88]], device=dev, dtype=torch.float32)
    offs = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=dev, dtype=torch.float32).view(1, 1, 5)

    best_loss = torch.full((B,), float("inf"), device=dev)
    best_em = em_init.detach().clone()
    best_ub = ub_init.detach().clone()

    # Common Random Numbers (CRN): fixed stratified fabrication noise clones give Adam a smooth,
    # non-flickering robustness surface (dramatically better convergence than fresh noise per step!).
    gen = torch.Generator(device=dev).manual_seed(2026)
    noise_mask = torch.ones((1, M, 1), device=dev)
    noise_mask[:, 0, :] = 0.0  # clone 0 is strictly nominal (zero noise!)
    em_n_fixed = torch.zeros((B, M, 4), device=dev)
    em_n_fixed[:, :, 0:2] = torch.randn((B, M, 2), device=dev, generator=gen) * (s_xy * 0.8)
    em_n_fixed[:, :, 2:4] = torch.randn((B, M, 2), device=dev, generator=gen) * (s_e * 0.5)
    em_n_fixed = em_n_fixed * noise_mask

    ub_n_fixed = torch.zeros((B, M, U, 4), device=dev)
    ub_n_fixed[:, :, :, 0:2] = torch.randn((B, M, U, 2), device=dev, generator=gen) * s_xy
    ub_n_fixed[:, :, :, 2] = torch.randn((B, M, U), device=dev, generator=gen) * s_th
    ub_n_fixed[:, :, :, 3] = torch.randn((B, M, U), device=dev, generator=gen) * s_e
    ub_n_fixed = ub_n_fixed * noise_mask.unsqueeze(2)

    for step in range(steps):
        # Cosine LR schedule
        cur_lr = lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        em_c = torch.stack([
            em_p[:, 0].clamp(-5.4, 5.4),
            em_p[:, 1].clamp(0.1, 4.2),
            em_p[:, 2].clamp(-3.6, 3.6),
            em_p[:, 3].clamp(-2.1, 3.4),
        ], dim=1)
        ub_c = torch.stack([
            ub_p[:, :, 0].clamp(WORLD_X_MIN + 0.6, WORLD_X_MAX - 0.6),
            ub_p[:, :, 1].clamp(WORLD_Y_MIN + 0.6, WORLD_Y_MAX - 0.6),
            ub_p[:, :, 2].clamp(-0.44 * math.pi, 0.44 * math.pi),
            ub_p[:, :, 3].clamp(MIN_RESTITUTION + 0.02, e_max),
        ], dim=-1)

        # Broadcast to (B, M, ...) and apply smooth CRN fabrication perturbations
        em_m = em_c.unsqueeze(1).expand(B, M, 4) + em_n_fixed
        ub_m = ub_c.unsqueeze(1).expand(B, M, U, 4) + ub_n_fixed

        em_f = em_m.reshape(BM, 4)
        ub_f = ub_m.reshape(BM, U, 4)
        seq_bars = ub_f.index_select(1, slots)  # (BM, K, 4)

        px, py, vx, vy = em_f[:, 0], em_f[:, 1], em_f[:, 2], em_f[:, 3]
        t = torch.full((BM,), t_emit, device=dev, dtype=torch.float32)

        hit_t, hit_s, hit_vn, arc_pts = [], [], [], []
        for k in range(K):
            bx, by, th, e = seq_bars[:, k, 0], seq_bars[:, k, 1], seq_bars[:, k, 2], seq_bars[:, k, 3]
            ux, uy = torch.cos(th), torch.sin(th)
            nx_b, ny_b = -uy, ux

            c_base = (px - bx) * nx_b + (py - by) * ny_b
            sign = torch.where(c_base >= 0.0, 1.0, -1.0)
            a = 0.5 * g * ny_b
            b_lin = vx * nx_b + vy * ny_b
            c = c_base - sign * R

            disc_raw = b_lin * b_lin - 4.0 * a * c
            is_real = disc_raw >= 0.0
            sq = torch.sqrt(disc_raw.clamp(min=1e-8))
            a_safe = torch.where(a.abs() < 1e-5, torch.where(a >= 0.0, 1e-5, -1e-5), a)
            r1 = (-b_lin - sq) / (2.0 * a_safe)
            r2 = (-b_lin + sq) / (2.0 * a_safe)

            fnx, fny = sign * nx_b, sign * ny_b
            vn1 = -(vx * fnx + (vy + g * r1) * fny)
            vn2 = -(vx * fnx + (vy + g * r2) * fny)
            ok1 = is_real & (r1 > 0.02) & (vn1 > 0.05)
            ok2 = is_real & (r2 > 0.02) & (vn2 > 0.05)
            dt_quad = torch.minimum(torch.where(ok1, r1, 1e6), torch.where(ok2, r2, 1e6))
            quad_ok = ok1 | ok2

            b_safe = torch.where(b_lin.abs() < 1e-5, -1e-5, b_lin)
            r_lin = -c / b_safe
            lin_ok = (r_lin > 0.02) & (-(vx * fnx + (vy + g * r_lin) * fny) > 0.05)
            use_lin = a.abs() < 1e-4
            dt_ch = torch.where(use_lin, r_lin, dt_quad)
            step_ok = torch.where(use_lin, lin_ok, quad_ok)
            t_ap = (-b_lin / (2.0 * a_safe)).clamp(0.06, 1.2)
            dt = torch.where(step_ok, dt_ch, t_ap).clamp(0.02, 2.5)

            if k < K:
                dt_s = dt.unsqueeze(1) * alphas
                sx = px.unsqueeze(1) + vx.unsqueeze(1) * dt_s
                sy = py.unsqueeze(1) + vy.unsqueeze(1) * dt_s + 0.5 * g * dt_s * dt_s
                arc_pts.append(torch.stack([sx, sy], dim=-1))

            hx = px + vx * dt
            hy = py + vy * dt + 0.5 * g * dt * dt
            vy_in = vy + g * dt
            vn = -(vx * fnx + vy_in * fny)
            s = (hx - bx) * ux + (hy - by) * uy

            vn_pos = vn.clamp(min=0.0)
            vx = vx + (1.0 + e) * vn_pos * fnx
            vy = vy_in + (1.0 + e) * vn_pos * fny
            px = hx + 1e-4 * fnx
            py = hy + 1e-4 * fny
            t = t + dt

            hit_t.append(t)
            hit_s.append(s)
            hit_vn.append(vn)

        pred_t = torch.stack(hit_t, dim=1).view(B, M, K)
        pred_s = torch.stack(hit_s, dim=1).view(B, M, K)
        pred_vn = torch.stack(hit_vn, dim=1).view(B, M, K)
        hl_3 = hl_seq.view(1, 1, K)
        tgt_3 = tgt_t.view(1, 1, K)

        # 1. Nominal exact timing + expected noisy timing (scaled to balance 5ms^2 = 2.5e-5 vs edge margin!)
        err_nom = ((pred_t[:, 0, :] - tgt_t) ** 2).mean(dim=1)
        err_noisy = ((pred_t[:, 1:, :] - tgt_3) ** 2).mean(dim=(1, 2))
        loss_t = 18000.0 * err_nom + 9000.0 * err_noisy

        # 2. Dead-center bar margin (keep |s| <= 0.35*L even under noise!)
        s_rel = pred_s.abs() / hl_3.clamp(min=0.1)
        loss_edge = 12.0 * torch.relu(s_rel - 0.35).pow(2).mean(dim=(1, 2)) + 1.2 * (s_rel ** 2).mean(dim=(1, 2))

        # 3. Direct Lyapunov / inter-clone sensitivity variance minimization!
        var_t = pred_t[:, 1:, :].var(dim=1, unbiased=False).mean(dim=1)
        var_s = (pred_s[:, 1:, :] / hl_3.clamp(min=0.1)).var(dim=1, unbiased=False).mean(dim=1)
        loss_var = 4500.0 * var_t + 18.0 * var_s

        # 4. Impact speed & gentle angle regularization (reduces grazing sensitivity!)
        loss_vn = 4.0 * torch.relu(0.95 - pred_vn).pow(2).mean(dim=(1, 2))
        loss_th = 0.5 * torch.relu(ub_c[:, :, 2].abs() - 0.72).pow(2).mean(dim=1)

        # 5. Non-overlapping bars + arc clearance on nominal clone (m = 0)
        ux_u = torch.cos(ub_c[:, :, 2]).unsqueeze(2)
        uy_u = torch.sin(ub_c[:, :, 2]).unsqueeze(2)
        hl_u = bar_hls.view(1, U, 1)
        pts_u = torch.stack([
            ub_c[:, :, 0:1] + offs * hl_u * ux_u,
            ub_c[:, :, 1:2] + offs * hl_u * uy_u,
        ], dim=-1)  # (B, U, 5, 2)
        diff_uu = pts_u.unsqueeze(2).unsqueeze(4) - pts_u.unsqueeze(1).unsqueeze(3)  # (B, U, U, 5, 5, 2)
        d_uu = torch.sqrt((diff_uu ** 2).sum(dim=-1).clamp(min=1e-6)).amin(dim=(3, 4))  # (B, U, U)
        eye = torch.eye(U, device=dev, dtype=torch.bool).unsqueeze(0)
        d_uu = d_uu.masked_fill(eye, 10.0)
        loss_sep = 28.0 * torch.relu(0.42 - d_uu).pow(2).mean(dim=(1, 2))

        # Arc clearance on nominal clone (every bar clears every non-target arc!)
        arcs_nom = torch.stack(arc_pts, dim=1).view(B, M, K, 5, 2)[:, 0]  # (B, K, 5, 2)
        # Distance from each arc point (B, K, 5, 1, 2) to each bar center/segment (B, 1, 1, U, 5, 2)
        ap = arcs_nom.unsqueeze(3).unsqueeze(4)  # (B, K, 5, 1, 1, 2)
        bp = pts_u.unsqueeze(1).unsqueeze(2)     # (B, 1, 1, U, 5, 2)
        d_ab = torch.sqrt(((ap - bp) ** 2).sum(dim=-1).clamp(min=1e-6)).amin(dim=4)  # (B, K, 5, U)
        # Mask out target bar at step k and departure bar at step k-1
        u_idx = torch.arange(U, device=dev).view(1, 1, U)
        tgt_m = (u_idx == slots.view(1, K, 1))
        prev_slots = torch.cat([torch.full((1,), -1, device=dev, dtype=torch.long), slots[:-1]])
        prev_m = (u_idx == prev_slots.view(1, K, 1))
        ign = (tgt_m | prev_m).unsqueeze(2)  # (1, K, 1, U)
        d_ab = d_ab.masked_fill(ign, 10.0)
        loss_arc = 35.0 * torch.relu(COLLISION_RADIUS + 0.14 - d_ab).pow(2).mean(dim=(1, 2, 3))

        per_b = loss_t + loss_edge + loss_var + loss_vn + loss_th + loss_sep + loss_arc
        total = per_b.sum()
        total.backward()
        torch.nn.utils.clip_grad_norm_([em_p, ub_p], 1.5)
        opt.step()

        with torch.no_grad():
            imp = per_b < best_loss
            best_loss = torch.where(imp, per_b, best_loss)
            best_em = torch.where(imp.view(B, 1), em_c, best_em)
            best_ub = torch.where(imp.view(B, 1, 1), ub_c, best_ub)

    return best_em.detach(), best_ub.detach()


# =============================================================================
# 1:1 Millimeter-Scale Laser-Cut / 3D-Print SVG Blueprint Generator
# =============================================================================

def export_fabrication_blueprint_svg(
    c: Contraption,
    target_score: List[ScoreEvent],
    robust_stats: List[Dict],
    out_path: Path,
) -> None:
    """Exports a clean 1:1 mm-scale tabletop blueprint (100 mm/unit, 22 mm marble) with +/-3sigma arc envelopes."""
    sim_end = max(s.time for s in target_score) + 0.15
    nom_evs, nom_trajs = simulate_ccd(c, t_end=sim_end, record_trajectories=True, traj_dt=1.0 / 120.0)

    # Also sample 18 laser-cut perturbed arcs to visualize physical tolerance envelope
    rng = np.random.default_rng(7)
    pert_trajs = []
    for _ in range(18):
        cp = perturb_contraption(c, rng, sigma_mm=0.15, sigma_deg=0.08, sigma_e_pct=0.5, sigma_em_mm=0.15)
        _, pt = simulate_ccd(cp, t_end=sim_end, record_trajectories=True, traj_dt=1.0 / 90.0)
        if pt and len(pt[0]) > 2:
            pert_trajs.append(pt[0])

    # Compute mm bounds (1 world unit = 100 mm)
    xs_mm = [c.emitters[0].x * SCALE_MM_PER_UNIT]
    ys_mm = [c.emitters[0].y * SCALE_MM_PER_UNIT]
    for b in c.bars:
        xs_mm += [(b.x - b.half_length) * SCALE_MM_PER_UNIT, (b.x + b.half_length) * SCALE_MM_PER_UNIT]
        ys_mm += [(b.y - b.half_length) * SCALE_MM_PER_UNIT, (b.y + b.half_length) * SCALE_MM_PER_UNIT]
    if nom_trajs and len(nom_trajs[0]) > 0:
        xs_mm += (nom_trajs[0][:, 1] * SCALE_MM_PER_UNIT).tolist()
        ys_mm += (nom_trajs[0][:, 2] * SCALE_MM_PER_UNIT).tolist()

    pad = 45.0
    x0, x1 = min(xs_mm) - pad, max(xs_mm) + pad
    y0, y1 = min(ys_mm) - pad, max(ys_mm) + pad
    w_mm = round(x1 - x0, 1)
    h_mm = round(y1 - y0, 1)

    def sx(wx: float) -> float:
        return wx * SCALE_MM_PER_UNIT - x0

    def sy(wy: float) -> float:
        return y1 - wy * SCALE_MM_PER_UNIT  # SVG Y points down

    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    def p_name(p: int) -> str:
        return f"{note_names[p % 12]}{p // 12 - 1}"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_mm}mm" height="{h_mm}mm" viewBox="0 0 {w_mm} {h_mm}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#0f1218"/>',
        f'<rect x="6" y="6" width="{w_mm-12:.1f}" height="{h_mm-12:.1f}" rx="8" fill="none" stroke="#2c3545" stroke-width="1.2" stroke-dasharray="6,4"/>',
    ]

    # 20 mm fabrication grid
    gx = math.ceil(x0 / 20.0) * 20.0
    while gx < x1:
        px = gx - x0
        lines.append(f'<line x1="{px:.1f}" y1="10" x2="{px:.1f}" y2="{h_mm-10:.1f}" stroke="#1b2230" stroke-width="0.5"/>')
        gx += 20.0
    gy = math.ceil(y0 / 20.0) * 20.0
    while gy < y1:
        py = y1 - gy
        lines.append(f'<line x1="10" y1="{py:.1f}" x2="{w_mm-10:.1f}" y2="{py:.1f}" stroke="#1b2230" stroke-width="0.5"/>')
        gy += 20.0

    # Perturbed trajectory cloud (laser-cut tolerance envelope)
    for tr in pert_trajs:
        pts = " ".join(f"{sx(float(p[1])):.1f},{sy(float(p[2])):.1f}" for p in tr)
        lines.append(f'<polyline points="{pts}" fill="none" stroke="#38bdf8" stroke-opacity="0.16" stroke-width="1.2"/>')

    # Nominal trajectory
    if nom_trajs and len(nom_trajs[0]) > 0:
        pts = " ".join(f"{sx(float(p[1])):.1f},{sy(float(p[2])):.1f}" for p in nom_trajs[0])
        lines.append(f'<polyline points="{pts}" fill="none" stroke="#f97316" stroke-width="2.0" stroke-dasharray="5,3"/>')

    # Emitter + launch vector
    em = c.emitters[0]
    ex_s, ey_s = sx(em.x), sy(em.y)
    lines.append(f'<circle cx="{ex_s:.1f}" cy="{ey_s:.1f}" r="11.0" fill="#f97316" fill-opacity="0.25" stroke="#f97316" stroke-width="1.8"/>')
    lines.append(f'<circle cx="{ex_s:.1f}" cy="{ey_s:.1f}" r="2.2" fill="#ffffff"/>')
    vx_s, vy_s = em.vx * 14.0, -em.vy * 14.0
    lines.append(f'<line x1="{ex_s:.1f}" y1="{ey_s:.1f}" x2="{ex_s+vx_s:.1f}" y2="{ey_s+vy_s:.1f}" stroke="#f97316" stroke-width="2.0"/>')
    lines.append(f'<text x="{ex_s+15:.1f}" y="{ey_s-6:.1f}" fill="#fed7aa" font-family="monospace" font-size="9">DROP (22mm marble)</text>')

    # Bars with exact mm length, angle, dowel holes, and contact points
    for bi, b in enumerate(c.bars):
        bx_s, by_s = sx(b.x), sy(b.y)
        hl_mm = b.half_length * SCALE_MM_PER_UNIT
        deg_svg = -math.degrees(b.theta)  # SVG y-axis inverted
        deg_real = math.degrees(b.theta)
        lines.append(f'<g transform="translate({bx_s:.2f},{by_s:.2f}) rotate({deg_svg:.2f})">')
        lines.append(f'  <rect x="{-hl_mm:.2f}" y="-4.5" width="{2*hl_mm:.2f}" height="9.0" rx="3.5" fill="#d97706" fill-opacity="0.85" stroke="#fef3c7" stroke-width="1.2"/>')
        # M3 mounting dowel holes at +/- 0.72*L
        d_off = 0.72 * hl_mm
        lines.append(f'  <circle cx="{-d_off:.2f}" cy="0" r="1.6" fill="#0f1218" stroke="#fef3c7" stroke-width="0.7"/>')
        lines.append(f'  <circle cx="{d_off:.2f}" cy="0" r="1.6" fill="#0f1218" stroke="#fef3c7" stroke-width="0.7"/>')
        lines.append('</g>')
        label = f"B{bi+1} {p_name(b.pitch)} | {2*hl_mm:.0f}mm | {deg_real:+.1f}deg | e={b.restitution:.2f}"
        lines.append(f'<text x="{bx_s:.1f}" y="{by_s+18:.1f}" text-anchor="middle" fill="#e2e8f0" font-family="monospace" font-size="8.5">{label}</text>')

    # Impact markers
    for k, ev in enumerate(nom_evs):
        if ev.pitch > 0:
            lines.append(f'<circle cx="{sx(ev.hit_x):.1f}" cy="{sy(ev.hit_y):.1f}" r="3.2" fill="#22c55e" stroke="#052e16" stroke-width="0.8"/>')

    # Title & fabrication spec block
    laser_s = next((r["exact_seq_survival_pct"] for r in robust_stats if "Laser" in r["tier"]), 0.0)
    cnc_s = next((r["exact_seq_survival_pct"] for r in robust_stats if "CNC" in r["tier"]), 0.0)
    print_s = next((r["exact_seq_survival_pct"] for r in robust_stats if "Fine 3D" in r["tier"]), 0.0)
    lines.append(f'<text x="16" y="24" fill="#f8fafc" font-family="sans-serif" font-weight="bold" font-size="12">MarbleSynth 1:1 Fabrication Blueprint ({len(c.bars)} Static Bars · {len(target_score)} Notes · 100% Passive e&lt;=0.94)</text>')
    lines.append(f'<text x="16" y="38" fill="#94a3b8" font-family="monospace" font-size="9">Board: {w_mm:.0f} x {h_mm:.0f} mm | Marble: 22 mm steel/glass | M3 dowel holes | Survival: CNC {cnc_s:.0f}% · Laser {laser_s:.0f}% · Fine 3D {print_s:.0f}%</text>')
    lines.append('</svg>')

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    part2_only = "--part2-only" in sys.argv
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load models
    ck = torch.load(ROOT / "checkpoints" / "marble_pilot_rl.pt", map_location=device, weights_only=False)
    pilot = MarblePilotRL(MarblePilotConfig(**ck["config"])).to(device)
    pilot.load_state_dict(ck["model_state_dict"])
    pilot.eval()

    sck = torch.load(ROOT / "checkpoints" / "sharedbar_49m_rl.pt", map_location=device, weights_only=False)
    smod = SharedBarSynth42M(SharedBarConfig(**sck["config"])).to(device)
    smod.load_state_dict(sck["model_state_dict"])
    smod.eval()
    polisher = CUDAGraphSharedPolisher(batch_size=64, device=device)

    out_json = RESULTS_DIR / "robustness.json"
    existing = json.loads(out_json.read_text(encoding="utf-8")) if (part2_only and out_json.exists()) else {}

    # =========================================================================
    # PART 1: Manufacturing Tolerance & Lyapunov Analysis across 3 Regimes
    # =========================================================================
    if part2_only and "horizon_regimes" in existing:
        regimes_out = existing["horizon_regimes"]
    else:
        print("=" * 78)
        print("PART 1: Manufacturing Tolerance & Lyapunov Sensitivity across Horizon Regimes")
        print("=" * 78, flush=True)

        regimes_out = {}
        for label, mid, mode, tb in [
            ("Short Coaster (Interstellar, 19n)", "interstellar", "compact", 4.0),
            ("Short Coaster (Tetris, 19n)", "tetris", "compact", 4.0),
            ("Long Coaster (Tetris Full, 90n)", "tetris_full", "compact", 11.0),
        ]:
            evs = BUILTIN_MELODIES[mid]["events"]
            sol = synthesize_with_rl_sync_beam(evs, pilot, device, mode=mode, seed=0, enable_lm=(len(evs) <= 32), time_budget_s=tb)
            assert sol is not None
            c, rep = sol
            used = rep.get("used_score", evs)
            lyap = estimate_lyapunov_exponent(c, used, n_trials=40)
            tier_res = [evaluate_fabrication_robustness(c, used, tier, n_trials=100, seed=100 + ti) for ti, tier in enumerate(FAB_TIERS)]
            regimes_out[label] = {
                "n_notes": len(used),
                "n_bars": len(c.bars),
                "lyapunov": lyap,
                "tiers": tier_res,
            }
            print(f"\n  {label} ({len(c.bars)} bars) | Lyapunov lambda={lyap['lyapunov_per_bounce']}/bounce (x{lyap['amplification_per_bounce']}/bounce)", flush=True)
            for tr in tier_res:
                print(f"    {tr['tier']:18s}: exact_seq={tr['exact_seq_survival_pct']:5.1f}% | prefix={tr['mean_correct_prefix']:5.2f}/{tr['n_target']} bounces", flush=True)

    # =========================================================================
    # PART 2: Standard Polish vs. Robustness-Aware Differentiable Polish (16 Harder N=7..10 Chambers)
    # =========================================================================
    print("\n" + "=" * 78)
    print("PART 2: Standard Polish vs. Domain-Randomized Robust Polish (16 Held-Out N=7..10 Chambers)")
    print("=" * 78, flush=True)

    npz_path = ROOT / "data" / "shared_val_512.npz"
    d = np.load(npz_path)

    std_scores: Dict[str, List[float]] = {t["name"]: [] for t in FAB_TIERS}
    rob_scores: Dict[str, List[float]] = {t["name"]: [] for t in FAB_TIERS}
    std_lyaps, rob_lyaps = [], []
    std_edges, rob_edges = [], []
    n_eval = 0

    best_fab_chamber = None
    best_fab_score = -1.0

    for idx in range(int(d["emitters"].shape[0])):
        if n_eval >= 16:
            break
        N = int(d["n_notes"][idx])
        U = int(d["n_bars"][idx])
        if N < 7 or N > 10 or U > 6:
            continue
        times = d["note_times"][idx, :N].tolist()
        slots = d["note_slots"][idx, :N].tolist()
        hls = d["bar_hl"][idx, :U].tolist()
        slot_pitches = [int(round(96 - ((hl - 0.30) / 0.34) * 60)) for hl in hls]
        seen = set()
        for u in range(U):
            while slot_pitches[u] in seen:
                slot_pitches[u] = min(96, slot_pitches[u] + 1)
            seen.add(slot_pitches[u])
        target_score = [ScoreEvent(time=times[k], pitch=slot_pitches[slots[k]], velocity=0.8, voice=0) for k in range(N)]

        slot_t = torch.tensor(slots, device=device, dtype=torch.long)
        hl_t = torch.tensor(hls, device=device, dtype=torch.float32)
        time_t = torch.tensor(times, device=device, dtype=torch.float32)

        em_raw, ub_raw = smod.generate(times, slots, hls, num_candidates=64, temperature=0.92, device=device)
        em_std, ub_std, _ = polisher.polish(em_raw, ub_raw, slot_t, hl_t, time_t, t_emit=0.0, steps=180)

        # Pick best standard exact candidate (lowest nominal MAE, matching standard production selection)
        sim_end = target_score[-1].time + 0.10
        em_np, ub_np = em_std.cpu().numpy(), ub_std.cpu().numpy()
        std_c = None
        std_idx_list = []
        best_mae = 1e9
        for i in range(64):
            c_i = shared_tensors_to_contraption(em_np[i], ub_np[i], slot_pitches, t_emit=0.0)
            rep_i = verify_contraption_against_score(c_i, target_score, t_end=sim_end)
            if rep_i["exact_match"] and rep_i["max_err_ms"] <= 15.0:
                std_idx_list.append(i)
                if rep_i["mae_ms"] < best_mae:
                    best_mae = rep_i["mae_ms"]
                    std_c = c_i
        if std_c is None:
            continue

        # Initialize 16 seeds for CRN Robustness-Aware Polish from top standard exact solutions
        top_ids = (std_idx_list * 16)[:16]
        em_seed = em_std[top_ids].clone()
        ub_seed = ub_std[top_ids].clone()
        em_seed[4:] += torch.randn_like(em_seed[4:]) * 0.012
        ub_seed[4:] += torch.randn_like(ub_seed[4:]) * 0.012

        em_rob, ub_rob = robust_polish_shared_bars_gpu(
            em_seed, ub_seed, slot_t, hl_t, time_t,
            t_emit=0.0, steps=220, lr=0.008, n_clones=16,
            sigma_mm=0.55, sigma_deg=0.30, sigma_e_pct=1.5, passive_only=False,
        )
        em_rnp, ub_rnp = em_rob.cpu().numpy(), ub_rob.cpu().numpy()

        # Compare standard winner + all 16 robust-polished candidates on quick validation noise
        std_q = evaluate_fabrication_robustness(std_c, target_score, FAB_TIERS[3], n_trials=40, seed=400)
        rob_c = std_c
        best_r_surv = std_q["exact_seq_survival_pct"]
        for i in range(16):
            c_r = shared_tensors_to_contraption(em_rnp[i], ub_rnp[i], slot_pitches, t_emit=0.0)
            rep_r = verify_contraption_against_score(c_r, target_score, t_end=sim_end)
            if rep_r["exact_match"] and rep_r["max_err_ms"] <= 15.0:
                quick = evaluate_fabrication_robustness(c_r, target_score, FAB_TIERS[3], n_trials=40, seed=500 + i)
                if quick["exact_seq_survival_pct"] > best_r_surv:
                    best_r_surv = quick["exact_seq_survival_pct"]
                    rob_c = c_r

        # Full 150-trial blind-CCD evaluation on FRESH seeds for BOTH Standard and Robust!
        n_eval += 1
        s_tiers = [evaluate_fabrication_robustness(std_c, target_score, tier, n_trials=150, seed=2000 + n_eval * 10 + ti) for ti, tier in enumerate(FAB_TIERS)]
        r_tiers = [evaluate_fabrication_robustness(rob_c, target_score, tier, n_trials=150, seed=2000 + n_eval * 10 + ti) for ti, tier in enumerate(FAB_TIERS)]
        for st, rt in zip(s_tiers, r_tiers):
            std_scores[st["tier"]].append(st["exact_seq_survival_pct"])
            rob_scores[rt["tier"]].append(rt["exact_seq_survival_pct"])

        ls = estimate_lyapunov_exponent(std_c, target_score, n_trials=30)
        lr_ = estimate_lyapunov_exponent(rob_c, target_score, n_trials=30)
        if ls["lyapunov_per_bounce"] is not None:
            std_lyaps.append(ls["lyapunov_per_bounce"])
        if lr_["lyapunov_per_bounce"] is not None:
            rob_lyaps.append(lr_["lyapunov_per_bounce"])

        def _max_edge(cc: Contraption) -> float:
            ev_m, _ = simulate_ccd(cc, t_end=sim_end)
            return max((abs(e.tangent_offset) / cc.bars[e.bar_idx].half_length for e in ev_m if e.pitch > 0), default=1.0)
        std_edges.append(_max_edge(std_c))
        rob_edges.append(_max_edge(rob_c))

        print(
            f"  Loop #{n_eval:2d} (U={U}, N={N:2d}): "
            f"Laser {s_tiers[1]['exact_seq_survival_pct']:5.1f}% -> {r_tiers[1]['exact_seq_survival_pct']:5.1f}% | "
            f"Fine3D {s_tiers[2]['exact_seq_survival_pct']:5.1f}% -> {r_tiers[2]['exact_seq_survival_pct']:5.1f}% | "
            f"Std3D {s_tiers[3]['exact_seq_survival_pct']:5.1f}% -> {r_tiers[3]['exact_seq_survival_pct']:5.1f}% | "
            f"max|s|/L {std_edges[-1]:.2f}->{rob_edges[-1]:.2f}",
            flush=True,
        )

        # Attempt a 100% PASSIVE (e <= 0.94) fabricable hero chamber for the 1:1 SVG blueprint!
        if U <= 5:
            em_pas, ub_pas = robust_polish_shared_bars_gpu(
                em_seed[:8], ub_seed[:8], slot_t, hl_t, time_t,
                t_emit=0.0, steps=220, lr=0.012, n_clones=16,
                sigma_mm=0.50, sigma_deg=0.25, sigma_e_pct=1.2, passive_only=True,
            )
            ep_np, up_np = em_pas.cpu().numpy(), ub_pas.cpu().numpy()
            for pi in range(8):
                cp_i = shared_tensors_to_contraption(ep_np[pi], up_np[pi], slot_pitches, t_emit=0.0)
                if all(b.restitution <= 0.95 for b in cp_i.bars):
                    rep_p = verify_contraption_against_score(cp_i, target_score, t_end=sim_end)
                    if rep_p["exact_match"] and rep_p["max_err_ms"] <= 15.0:
                        p_tiers = [evaluate_fabrication_robustness(cp_i, target_score, tier, n_trials=120, seed=7000 + ti) for ti, tier in enumerate(FAB_TIERS)]
                        sc_fab = p_tiers[1]["exact_seq_survival_pct"] + p_tiers[2]["exact_seq_survival_pct"] + 4.0 * (N - U)
                        if sc_fab > best_fab_score:
                            best_fab_score = sc_fab
                            best_fab_chamber = (cp_i, target_score, p_tiers)

    comp_summary = []
    print("\n=== SUMMARY: Standard Polish vs. Robustness-Aware Differentiable Polish ===")
    for t in FAB_TIERS:
        tn = t["name"]
        sm = round(float(np.mean(std_scores[tn])), 1)
        rm = round(float(np.mean(rob_scores[tn])), 1)
        comp_summary.append({
            "tier": tn,
            "sigma_mm": t["sigma_mm"],
            "sigma_deg": t["sigma_deg"],
            "standard_survival_pct": sm,
            "robust_survival_pct": rm,
            "gain_pts": round(rm - sm, 1),
        })
        print(f"  {tn:18s}: Standard={sm:5.1f}%  ->  RobustPolish={rm:5.1f}%  (gain {rm-sm:+5.1f} pts)", flush=True)

    # Export 1:1 mm-scale SVG blueprint of best 100% passive robust chamber
    blueprint_info = existing.get("passive_blueprint") if part2_only else None
    if best_fab_chamber is not None:
        bf_c, bf_sc, bf_tiers = best_fab_chamber
        svg_path = RESULTS_DIR / "fabrication_blueprint.svg"
        export_fabrication_blueprint_svg(bf_c, bf_sc, bf_tiers, svg_path)
        blueprint_info = {
            "svg_path": str(svg_path),
            "n_bars": len(bf_c.bars),
            "n_notes": len(bf_sc),
            "max_restitution": round(max(b.restitution for b in bf_c.bars), 3),
            "tiers": bf_tiers,
        }
        print(f"\nExported 1:1 mm-scale 100% PASSIVE blueprint ({len(bf_c.bars)} bars, {len(bf_sc)} notes, max_e={blueprint_info['max_restitution']}) -> {svg_path}", flush=True)

    payload = {
        "scale_mm_per_unit": SCALE_MM_PER_UNIT,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "horizon_regimes": regimes_out,
        "robust_polish_comparison": {
            "n_chambers": n_eval,
            "by_tier": comp_summary,
            "std_mean_lyapunov": round(float(np.mean(std_lyaps)), 4) if std_lyaps else None,
            "rob_mean_lyapunov": round(float(np.mean(rob_lyaps)), 4) if rob_lyaps else None,
            "std_mean_max_edge_ratio": round(float(np.mean(std_edges)), 3) if std_edges else None,
            "rob_mean_max_edge_ratio": round(float(np.mean(rob_edges)), 3) if rob_edges else None,
        },
        "passive_blueprint": blueprint_info,
    }
    out_json = RESULTS_DIR / "robustness.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved full robustness & fabrication study to {out_json} in {payload['elapsed_sec']}s!")


if __name__ == "__main__":
    main()
