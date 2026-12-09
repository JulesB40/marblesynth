"""
Shared-Bar MarbleSynth: 1 Physical Bar Per Unique Pitch (True Instrument Mode).

Why this is genuinely hard for non-neural solvers (and easy to sample forward):
  - Forward sampling: Place U in [3, 7] bars arranged in an inward-facing acoustic
    chamber (concave rings, V-valleys, dual-wall pinball cavities, stacked arcs),
    drop a marble, and run blind CCD (`simulate_ccd`). Harvest trajectories where
    the marble naturally revisits the SAME bars multiple times (8..16 bounces on
    only 3..7 unique bars!). Zero solver needed -> 50,000+ verified machines fast!
  - Inverse problem: Given a target sequence of (time_k, slot_id_k) where repeated
    pitches MUST strike the EXACT SAME physical bar, recover the shared bar poses
    and emitter state. Forward DFS fails because bar u is globally coupled across
    all timestamps where slot u recurs!
"""

from __future__ import annotations

import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .physics import (
    BAR_HALF_THICKNESS,
    COLLISION_RADIUS,
    GRAVITY_Y,
    MAX_RESTITUTION,
    MIN_RESTITUTION,
    PITCH_MAX,
    PITCH_MIN,
    WORLD_X_MAX,
    WORLD_X_MIN,
    WORLD_Y_MAX,
    WORLD_Y_MIN,
    Bar,
    Contraption,
    DifferentiableMarbleSim,
    Emitter,
    ScoreEvent,
    check_bars_non_overlapping,
    pitch_to_half_length,
    segment_to_segment_distance,
    simulate_ccd,
    verify_contraption_against_score,
)


def extract_pitch_slots(score_events: List[ScoreEvent]) -> Tuple[List[int], List[int], List[float]]:
    """
    Maps a melody's pitches into canonical 0..U-1 unique bar slot IDs (in order of first appearance).
    Returns:
      slot_ids:     length N list of ints in 0..U-1
      slot_pitches: length U list of unique MIDI pitches
      slot_hls:     length U list of bar half-lengths
    """
    pitch_to_slot: Dict[int, int] = {}
    slot_pitches: List[int] = []
    slot_ids: List[int] = []
    for ev in score_events:
        if ev.pitch not in pitch_to_slot:
            pitch_to_slot[ev.pitch] = len(slot_pitches)
            slot_pitches.append(int(ev.pitch))
        slot_ids.append(pitch_to_slot[ev.pitch])
    slot_hls = [pitch_to_half_length(p) for p in slot_pitches]
    return slot_ids, slot_pitches, slot_hls


def _sample_chamber_contraption(
    n_bars: int,
    rng: random.Random,
) -> Optional[Contraption]:
    """
    Samples a physically valid, non-overlapping inward-facing chamber of `n_bars` bars
    designed so a marble naturally rebounds repeatedly among the SAME bars.
    """
    archetype = rng.choice(["bowl", "ring", "valley", "pinball"])
    min_clear = 2.0 * BAR_HALF_THICKNESS + 0.16

    # Sample unique pitches for bar lengths (sorted or shuffled across slots)
    pitches = rng.sample(range(48, 88), n_bars)
    bars: List[Bar] = []

    cx = rng.uniform(-1.0, 1.0)
    cy = rng.uniform(-0.8, 0.4)
    rx = rng.uniform(1.6, 3.6)
    ry = rng.uniform(1.4, 3.0)

    for i in range(n_bars):
        hl = pitch_to_half_length(pitches[i])
        placed = False
        for _ in range(18):
            if archetype == "bowl":
                # Lower arc from -155 deg to -25 deg (cupping upward!)
                frac = (i + rng.uniform(0.15, 0.85)) / float(n_bars)
                ang = math.radians(-165.0 + 150.0 * frac)
                bx = cx + rx * math.cos(ang) + rng.uniform(-0.35, 0.35)
                by = cy + ry * math.sin(ang) + rng.uniform(-0.35, 0.35)
                # Tangent roughly perpendicular to radial vector (pointing inward)
                theta = ang + 0.5 * math.pi + rng.uniform(-0.28, 0.28)
            elif archetype == "ring":
                # Full ellipse around center
                ang = (2.0 * math.pi * i / float(n_bars)) + rng.uniform(-0.35, 0.35)
                bx = cx + rx * math.cos(ang) + rng.uniform(-0.35, 0.35)
                by = cy + ry * math.sin(ang) + rng.uniform(-0.35, 0.35)
                theta = ang + 0.5 * math.pi + rng.uniform(-0.32, 0.32)
            elif archetype == "valley":
                # Alternating left & right angled walls + bottom floor
                side = -1.0 if (i % 2 == 0) else 1.0
                tier = i // 2
                bx = cx + side * rng.uniform(0.8, 2.8)
                by = cy - 2.0 + tier * rng.uniform(0.9, 1.5) + rng.uniform(-0.25, 0.25)
                theta = -side * rng.uniform(0.18, 0.68)
            else:  # pinball
                bx = cx + rng.uniform(-3.2, 3.2)
                by = cy + rng.uniform(-2.6, 2.0)
                # Aim roughly toward center (cx, cy + 0.6)
                to_c = math.atan2((cy + 0.6) - by, cx - bx)
                theta = to_c - 0.5 * math.pi + rng.uniform(-0.4, 0.4)

            # Wrap theta into [-pi/2, pi/2]
            while theta > 0.5 * math.pi:
                theta -= math.pi
            while theta < -0.5 * math.pi:
                theta += math.pi

            if not (WORLD_X_MIN + 0.7 <= bx <= WORLD_X_MAX - 0.7 and WORLD_Y_MIN + 0.7 <= by <= WORLD_Y_MAX - 0.7):
                continue

            # Energetic restitutions keep marble alive across 8..16 bounces
            e = rng.uniform(0.82, MAX_RESTITUTION - 0.01)
            cand = Bar(x=bx, y=by, theta=theta, restitution=e, pitch=pitches[i], half_length=hl, voice=0)
            if all(segment_to_segment_distance(cand, prev) >= min_clear for prev in bars):
                bars.append(cand)
                placed = True
                break
        if not placed:
            return None

    # Emitter positioned above/inside the chamber aimed toward the first bar
    b0 = rng.choice(bars)
    x0 = cx + rng.uniform(-2.2, 2.2)
    y0 = max(b0.y + 0.9, cy + rng.uniform(1.2, 3.2))
    y0 = min(WORLD_Y_MAX - 0.5, y0)
    dt_aim = rng.uniform(0.25, 0.55)
    vx0 = (b0.x - x0) / dt_aim + rng.uniform(-0.4, 0.4)
    vy0 = (b0.y - y0 - 0.5 * GRAVITY_Y * dt_aim * dt_aim) / dt_aim + rng.uniform(-0.4, 0.4)
    vx0 = max(-4.8, min(4.8, vx0))
    vy0 = max(-3.2, min(3.8, vy0))

    return Contraption(emitters=[Emitter(x=x0, y=y0, vx=vx0, vy=vy0, t_emit=0.0, voice=0)], bars=bars)


def _worker_harvest_shared(args: Tuple[int, int, int, int, int, int]) -> Dict[str, np.ndarray]:
    """
    Fast forward simulation harvester:
    Generates `n_samples` verified shared-bar contraptions where:
      - Number of unique visited bars U is in [min_bars, max_bars]
      - Number of bounces N is in [min_notes, max_notes]
      - True bar reuse: N >= U + 2 (at least 2 repeated visits to existing bars!)
      - All inter-onset intervals are clean musical timings in [0.10s, 1.15s]
      - Only bars actually visited are kept (re-indexed 0..U-1 in order of first visit!)
    """
    n_samples, min_bars, max_bars, min_notes, max_notes, seed = args
    rng = random.Random(seed)

    emitters_arr = np.zeros((n_samples, 4), dtype=np.float32)
    bars_arr = np.zeros((n_samples, max_bars, 4), dtype=np.float32)      # [bx, by, theta, e]
    bar_hl_arr = np.zeros((n_samples, max_bars), dtype=np.float32)
    n_bars_arr = np.zeros((n_samples,), dtype=np.int16)

    note_times = np.zeros((n_samples, max_notes), dtype=np.float32)
    note_dts = np.zeros((n_samples, max_notes), dtype=np.float32)
    note_slots = np.zeros((n_samples, max_notes), dtype=np.int16)
    note_vns = np.zeros((n_samples, max_notes), dtype=np.float32)
    n_notes_arr = np.zeros((n_samples,), dtype=np.int16)

    count = 0
    while count < n_samples:
        n_cand_bars = rng.randint(min_bars, max_bars)
        c = _sample_chamber_contraption(n_cand_bars, rng)
        if c is None:
            continue

        events, _ = simulate_ccd(c, t_end=9.5, max_bounces_per_marble=max_notes + 4)
        if len(events) < min_notes:
            continue

        # Take prefix of valid musical timings (stop if a huge gap > 1.2s or micro-chatter < 0.08s occurs)
        valid_evs = []
        prev_t = 0.0
        for ev in events:
            dt = ev.time - prev_t
            if dt < 0.09 or dt > 1.15:
                break
            if ev.vn < 0.65:
                break
            valid_evs.append(ev)
            prev_t = ev.time
            if len(valid_evs) >= max_notes:
                break

        if len(valid_evs) < min_notes:
            continue

        # Optionally crop randomly between min_notes and len(valid_evs) for length diversity
        target_len = rng.randint(min_notes, len(valid_evs))
        prefix = valid_evs[:target_len]

        # Keep ONLY bars that were actually struck in prefix, re-indexed in order of first visit!
        old_to_new: Dict[int, int] = {}
        kept_bars: List[Bar] = []
        slots: List[int] = []
        for ev in prefix:
            if ev.bar_idx not in old_to_new:
                old_to_new[ev.bar_idx] = len(kept_bars)
                kept_bars.append(c.bars[ev.bar_idx])
            slots.append(old_to_new[ev.bar_idx])

        U = len(kept_bars)
        N = len(prefix)
        if U < min_bars or U > max_bars:
            continue
        # Require genuine bar reuse!
        if N < U + 2:
            continue

        # Verify pruned contraption (with unused bars removed) STILL produces identical events!
        pruned = Contraption(emitters=c.emitters, bars=kept_bars)
        sim_end = prefix[-1].time + 0.05
        re_evs, _ = simulate_ccd(pruned, t_end=sim_end, max_bounces_per_marble=N + 2)
        if len(re_evs) != N:
            continue
        ok = True
        for k in range(N):
            if re_evs[k].bar_idx != slots[k] or abs(re_evs[k].time - prefix[k].time) > 1e-3:
                ok = False
                break
        if not ok:
            continue

        em = pruned.emitters[0]
        emitters_arr[count] = [em.x, em.y, em.vx, em.vy]
        n_bars_arr[count] = U
        n_notes_arr[count] = N

        for u, b in enumerate(kept_bars):
            bars_arr[count, u] = [b.x, b.y, b.theta, b.restitution]
            bar_hl_arr[count, u] = b.half_length

        prev_t = 0.0
        for k, ev in enumerate(prefix):
            note_times[count, k] = ev.time
            note_dts[count, k] = ev.time - prev_t
            note_slots[count, k] = slots[k]
            note_vns[count, k] = ev.vn
            prev_t = ev.time

        count += 1

    return {
        "emitters": emitters_arr,
        "bars": bars_arr,
        "bar_hl": bar_hl_arr,
        "n_bars": n_bars_arr,
        "note_times": note_times,
        "note_dts": note_dts,
        "note_slots": note_slots,
        "note_vns": note_vns,
        "n_notes": n_notes_arr,
    }


def generate_shared_dataset(
    out_path: str,
    n_samples: int = 40000,
    min_bars: int = 3,
    max_bars: int = 7,
    min_notes: int = 6,
    max_notes: int = 16,
    n_workers: int = 10,
    seed: int = 2026,
) -> str:
    """Parallel harvester for verified shared-bar contraptions."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    n_workers = max(1, min(n_workers, os.cpu_count() or 4))
    chunk = n_samples // n_workers
    rem = n_samples - chunk * n_workers
    tasks = []
    for w in range(n_workers):
        nw = chunk + (1 if w < rem else 0)
        if nw > 0:
            tasks.append((nw, min_bars, max_bars, min_notes, max_notes, seed + w * 10007))

    if n_workers == 1:
        results = [_worker_harvest_shared(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_worker_harvest_shared, tasks))

    merged = {k: np.concatenate([r[k] for r in results], axis=0) for k in results[0].keys()}
    np.savez_compressed(out_path, **merged)
    return out_path


# =============================================================================
# GPU-Batched Differentiable Shared-Bar Polisher
# =============================================================================

def polish_shared_bars_gpu(
    emitters_init: torch.Tensor,   # (B, 4) -> [x0, y0, vx0, vy0]
    shared_bars_init: torch.Tensor,  # (B, U, 4) -> [bx, by, theta, e]
    slot_ids: torch.Tensor,        # (N,) Long in 0..U-1
    slot_hls: torch.Tensor,        # (U,) Float
    target_times: torch.Tensor,    # (N,) Float relative to t_emit
    t_emit: float = 0.0,
    steps: int = 160,
    lr: float = 0.045,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Simultaneously refines ONLY U shared bars + emitter across all B proposals on GPU!
    Autograd naturally sums timing & center gradients from EVERY bounce k that shares bar u!
    """
    device = shared_bars_init.device
    B, U, _ = shared_bars_init.shape
    N = slot_ids.shape[0]

    em_param = emitters_init.clone().detach().float().requires_grad_(True)
    ubars_param = shared_bars_init.clone().detach().float().requires_grad_(True)

    slot_ids_dev = slot_ids.to(device).long()
    slot_hls_dev = slot_hls.to(device).float()
    step_hls_b = slot_hls_dev[slot_ids_dev].unsqueeze(0).expand(B, -1)  # (B, N)
    mask = torch.ones(B, N, device=device, dtype=torch.bool)
    target_t_b = (target_times.to(device).float() + t_emit).unsqueeze(0).expand(B, -1)

    best_loss = torch.full((B,), float("inf"), device=device)
    best_em = em_param.detach().clone()
    best_ubars = ubars_param.detach().clone()

    opt = torch.optim.Adam([em_param, ubars_param], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for _step in range(steps):
        opt.zero_grad(set_to_none=True)

        em_clamped = torch.stack([
            em_param[:, 0].clamp(-5.2, 5.2),
            em_param[:, 1].clamp(0.2, 4.9),
            em_param[:, 2].clamp(-5.5, 5.5),
            em_param[:, 3].clamp(-4.2, 4.5),
        ], dim=1)
        em_full = torch.cat([em_clamped, torch.full((B, 1), t_emit, device=device)], dim=1)

        ubars_clamped = torch.stack([
            ubars_param[:, :, 0].clamp(WORLD_X_MIN + 0.5, WORLD_X_MAX - 0.5),
            ubars_param[:, :, 1].clamp(WORLD_Y_MIN + 0.5, WORLD_Y_MAX - 0.5),
            ubars_param[:, :, 2].clamp(-0.49 * math.pi, 0.49 * math.pi),
            ubars_param[:, :, 3].clamp(MIN_RESTITUTION + 0.02, MAX_RESTITUTION - 0.01),
        ], dim=-1)

        # Index shared U bars into the N-step bounce sequence!
        seq_bars = ubars_clamped[:, slot_ids_dev, :]  # (B, N, 4)

        sim = DifferentiableMarbleSim.forward(em_full, seq_bars, step_hls_b, mask)
        pred_t = sim["hit_times"]  # (B, N)
        pred_s = sim["hit_s"]      # (B, N)
        pred_vn = sim["hit_vn"]    # (B, N)
        arc_pts = sim["arc_points"]  # (B, N, 4, 2)

        # 1. Exact timing loss across all N bounces
        t_err = pred_t - target_t_b
        loss_time = (t_err ** 2).mean(dim=1) + 0.15 * t_err.abs().mean(dim=1)

        # 2. Keep all repeated hits safely inside each shared bar's finite length!
        margin_s = torch.relu(pred_s.abs() - 0.78 * step_hls_b)
        loss_center = (margin_s ** 2).mean(dim=1) + 0.02 * (pred_s / (step_hls_b + 1e-4)).pow(2).mean(dim=1)

        # 3. Strong audible bounce speed
        loss_vn = (torch.relu(1.0 - pred_vn) ** 2).mean(dim=1)

        # 4. Shared bar-bar non-overlap (U x U)
        bx = ubars_clamped[:, :, 0]
        by = ubars_clamped[:, :, 1]
        th = ubars_clamped[:, :, 2]
        ux = torch.cos(th)
        uy = torch.sin(th)
        L_u = slot_hls_dev.unsqueeze(0).expand(B, -1)

        offs = torch.tensor([-1.0, 0.0, 1.0], device=device).view(1, 1, 3)
        pts_x = (bx.unsqueeze(-1) + L_u.unsqueeze(-1) * offs * ux.unsqueeze(-1)).view(B, U * 3, 1)
        pts_y = (by.unsqueeze(-1) + L_u.unsqueeze(-1) * offs * uy.unsqueeze(-1)).view(B, U * 3, 1)
        rx = pts_x - bx.unsqueeze(1)
        ry = pts_y - by.unsqueeze(1)
        sp = (rx * ux.unsqueeze(1) + ry * uy.unsqueeze(1)).clamp(-L_u.unsqueeze(1), L_u.unsqueeze(1))
        d_bb = torch.sqrt((rx - sp * ux.unsqueeze(1)).pow(2) + (ry - sp * uy.unsqueeze(1)).pow(2) + 1e-8).view(B, U, 3, U)
        eye = torch.eye(U, device=device, dtype=torch.bool).view(1, U, 1, U)
        loss_bb = (torch.relu(0.25 - d_bb).pow(2) * (~eye).float()).sum(dim=(1, 2, 3)) / (U * max(1, U - 1) * 3.0)

        # 5. Arc clearance against non-incident shared bars (u != slot[k] and u != slot[k-1])
        ap_flat = arc_pts.view(B, N * 4, 2)
        rx_a = ap_flat[:, :, 0:1] - bx.unsqueeze(1)
        ry_a = ap_flat[:, :, 1:2] - by.unsqueeze(1)
        sp_a = (rx_a * ux.unsqueeze(1) + ry_a * uy.unsqueeze(1)).clamp(-L_u.unsqueeze(1), L_u.unsqueeze(1))
        d_ab = torch.sqrt((rx_a - sp_a * ux.unsqueeze(1)).pow(2) + (ry_a - sp_a * uy.unsqueeze(1)).pow(2) + 1e-8).view(B, N, 4, U)

        u_arange = torch.arange(U, device=device).view(1, 1, U)
        cur_s = slot_ids_dev.view(N, 1)
        prev_s = torch.cat([torch.tensor([-1], device=device), slot_ids_dev[:-1]]).view(N, 1)
        non_inc = ((u_arange != cur_s.unsqueeze(0)) & (u_arange != prev_s.unsqueeze(0))).unsqueeze(2).float()  # (1, N, 1, U)
        loss_arc = (torch.relu(COLLISION_RADIUS + 0.08 - d_ab).pow(2) * non_inc).sum(dim=(1, 2, 3)) / (non_inc.sum() + 1.0)

        per_sample = 65.0 * loss_time + 30.0 * loss_center + 4.0 * loss_vn + 45.0 * loss_bb + 45.0 * loss_arc

        with torch.no_grad():
            imp = per_sample < best_loss
            best_loss = torch.where(imp, per_sample, best_loss)
            best_em = torch.where(imp.unsqueeze(-1), em_clamped, best_em)
            best_ubars = torch.where(imp.unsqueeze(-1).unsqueeze(-1), ubars_clamped, best_ubars)

        per_sample.sum().backward()
        torch.nn.utils.clip_grad_norm_([em_param, ubars_param], max_norm=2.5)
        opt.step()
        sched.step()

    return best_em.detach(), best_ubars.detach()


def partition_shared_phrases(
    score_events: List[ScoreEvent],
    max_notes_per_marble: int = 4,
    min_marble_dt: float = 0.12,
) -> List[List[ScoreEvent]]:
    """
    Partitions a melody into M short phrases (3..4 notes per marble) that ALL share
    the EXACT SAME U physical bars!
    Splits automatically on:
      - consecutive identical pitches (e.g. A4 -> A4), since a non-horizontal shared
        bar cannot reflect a marble back onto itself without trapping all other visits!
      - intervals too fast (< min_marble_dt) or too long (> 0.95s)
      - phrase length reaching max_notes_per_marble (keeps degrees of freedom >= constraints!)
    """
    if not score_events:
        return []
    ordered = sorted(score_events, key=lambda e: (e.time, e.pitch))
    phrases: List[List[ScoreEvent]] = []
    cur: List[ScoreEvent] = []

    for ev in ordered:
        need_split = False
        if cur:
            dt = ev.time - cur[-1].time
            if len(cur) >= max_notes_per_marble:
                need_split = True
            elif ev.pitch == cur[-1].pitch:
                need_split = True
            elif dt < min_marble_dt or dt > 0.95:
                need_split = True
        if need_split:
            phrases.append(cur)
            cur = [ev]
        else:
            cur.append(ev)
    if cur:
        phrases.append(cur)
    return phrases


def _fast_diff_sim_short(
    em_full: torch.Tensor,         # (BM, 5) -> [x0, y0, vx0, vy0, t_emit]
    seq_bars: torch.Tensor,        # (BM, K_max, 4)
    step_hls: torch.Tensor,        # (BM, K_max)
    mask: torch.Tensor,            # (BM, K_max) bool
    alphas_4: torch.Tensor,        # (1, 4)
    alphas_exit: torch.Tensor,     # (1, 6)
    g: torch.Tensor,
    R: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Ultra-fast zero-allocation differentiable analytical bounce simulator for short
    phrases (K_max <= 5), plus post-final-bounce exit trajectory points so finished
    marbles are pushed cleanly out of the chamber!
    """
    BM, K, _ = seq_bars.shape
    px = em_full[:, 0]
    py = em_full[:, 1]
    vx = em_full[:, 2]
    vy = em_full[:, 3]
    t = em_full[:, 4]

    hit_times = []
    hit_s = []
    hit_vn = []
    arc_pts = []

    for k in range(K):
        bx = seq_bars[:, k, 0]
        by = seq_bars[:, k, 1]
        th = seq_bars[:, k, 2]
        e = seq_bars[:, k, 3]
        active = mask[:, k]

        ux = torch.cos(th)
        uy = torch.sin(th)
        nx_b = -uy
        ny_b = ux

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

        fnx = sign * nx_b
        fny = sign * ny_b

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

        dt_s = dt.unsqueeze(1) * alphas_4
        sx = px.unsqueeze(1) + vx.unsqueeze(1) * dt_s
        sy = py.unsqueeze(1) + vy.unsqueeze(1) * dt_s + 0.5 * g * dt_s * dt_s
        arc_pts.append(torch.stack([sx, sy], dim=-1))

        hx = px + vx * dt
        hy = py + vy * dt + 0.5 * g * dt * dt
        vy_in = vy + g * dt
        vn = -(vx * fnx + vy_in * fny)
        s = (hx - bx) * ux + (hy - by) * uy

        vn_pos = vn.clamp(min=0.0)
        vx_out = vx + (1.0 + e) * vn_pos * fnx
        vy_out = vy_in + (1.0 + e) * vn_pos * fny
        t_next = t + dt

        px = torch.where(active, hx + 1e-4 * fnx, px)
        py = torch.where(active, hy + 1e-4 * fny, py)
        vx = torch.where(active, vx_out, vx)
        vy = torch.where(active, vy_out, vy)
        t = torch.where(active, t_next, t)

        hit_times.append(t_next)
        hit_s.append(s)
        hit_vn.append(vn)

    # Sample post-final-bounce exit arc [0.10 .. 1.35s] so finished marble clears ALL shared bars!
    ex_x = px.unsqueeze(1) + vx.unsqueeze(1) * alphas_exit
    ex_y = py.unsqueeze(1) + vy.unsqueeze(1) * alphas_exit + 0.5 * g * alphas_exit * alphas_exit
    exit_pts = torch.stack([ex_x, ex_y], dim=-1)  # (BM, 6, 2)

    return (
        torch.stack(hit_times, dim=1),
        torch.stack(hit_s, dim=1),
        torch.stack(hit_vn, dim=1),
        torch.stack(arc_pts, dim=1),
        exit_pts,
    )


def polish_multi_marble_shared_gpu(
    emitters_init: torch.Tensor,     # (B, M, 4) -> [x0, y0, vx0, vy0]
    t_emits: torch.Tensor,           # (M,)
    shared_bars_init: torch.Tensor,  # (B, U, 4) -> [bx, by, theta, e]
    phrase_slots: torch.Tensor,      # (M, K_max) Long in 0..U-1
    phrase_times: torch.Tensor,      # (M, K_max) Float absolute target times
    phrase_mask: torch.Tensor,       # (M, K_max) Bool
    slot_hls: torch.Tensor,          # (U,) Float
    steps: int = 85,
    lr: float = 0.065,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Ultra-fast Joint Multi-Marble Shared-Bar GPU Polisher!
    Simulates all B * M marbles in parallel (K_max <= 4 bounces deep!) against the
    EXACT SAME U shared bars, with zero per-step CUDA allocations and early stopping!
    Returns (best_emitters (B, M, 4), best_ubars (B, U, 4), best_losses (B,)).
    """
    device = shared_bars_init.device
    B, M, _ = emitters_init.shape
    U = shared_bars_init.shape[1]
    K_max = phrase_slots.shape[1]

    em_param = emitters_init.clone().detach().float().requires_grad_(True)
    ub_param = shared_bars_init.clone().detach().float().requires_grad_(True)

    # Pre-allocate all constants ONCE outside the Adam loop!
    t_emits_bm = t_emits.to(device).float().view(1, M, 1).expand(B, M, 1).reshape(B * M, 1)
    p_slots = phrase_slots.to(device).long()               # (M, K_max)
    p_times_bm = phrase_times.to(device).float().unsqueeze(0).expand(B, -1, -1).reshape(B * M, K_max)
    p_mask_bm = phrase_mask.to(device).bool().unsqueeze(0).expand(B, -1, -1).reshape(B * M, K_max)
    p_mask_f = p_mask_bm.float()
    mask_denom = p_mask_f.view(B, M * K_max).sum(dim=1).clamp(min=1.0)

    slot_hls_d = slot_hls.to(device).float()               # (U,)
    L_u_b = slot_hls_d.unsqueeze(0).expand(B, -1)          # (B, U)
    L_u_bm = slot_hls_d.unsqueeze(0).expand(B * M, -1)     # (B*M, U)
    step_hls_bm = slot_hls_d[p_slots].unsqueeze(0).expand(B, -1, -1).reshape(B * M, K_max)

    alphas_4 = torch.tensor([[0.22, 0.44, 0.66, 0.84]], device=device)
    alphas_exit = torch.tensor([[0.12, 0.28, 0.48, 0.72, 1.00, 1.30]], device=device)
    offs_3 = torch.tensor([-1.0, 0.0, 1.0], device=device).view(1, 1, 3)
    eye_u = torch.eye(U, device=device, dtype=torch.bool).view(1, U, 1, U)
    g = torch.tensor(GRAVITY_Y, device=device)
    R = torch.tensor(COLLISION_RADIUS, device=device)

    # Precompute non-incident bar mask per phrase step (1, M, K_max, 1, U)
    u_rng = torch.arange(U, device=device).view(1, 1, 1, U)
    cur_s = p_slots.view(M, K_max, 1)
    prev_s = torch.cat([torch.full((M, 1), -1, device=device, dtype=torch.long), p_slots[:, :-1]], dim=1).view(M, K_max, 1)
    non_inc_m = ((u_rng != cur_s.unsqueeze(2)) & (u_rng != prev_s.unsqueeze(2)))  # (M, K_max, 1, U)
    non_inc_bm = (non_inc_m & phrase_mask.to(device).view(M, K_max, 1, 1)).unsqueeze(0).expand(B, -1, -1, -1, -1).reshape(B * M, K_max, 1, U).float()
    non_inc_denom = non_inc_bm.view(B, -1).sum(dim=1).clamp(min=1.0)

    # Final slot per marble (so exit arc clears all bars cleanly)
    last_idx = phrase_mask.to(device).long().sum(dim=1).clamp(min=1) - 1  # (M,)
    last_slots = p_slots[torch.arange(M, device=device), last_idx]        # (M,)
    exit_non_self = (torch.arange(U, device=device).view(1, U) != last_slots.view(M, 1)).unsqueeze(0).expand(B, -1, -1).reshape(B * M, 1, U).float()

    # Batch index helper to gather shared bars into (B, M, K_max, 4)
    b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, M, K_max)
    s_idx = p_slots.unsqueeze(0).expand(B, M, K_max)

    best_loss = torch.full((B,), float("inf"), device=device)
    best_em = em_param.detach().clone()
    best_ub = ub_param.detach().clone()

    opt = torch.optim.Adam([em_param, ub_param], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.06)

    for step in range(steps):
        opt.zero_grad(set_to_none=True)

        em_c = torch.stack([
            em_param[:, :, 0].clamp(-5.6, 5.6),
            em_param[:, :, 1].clamp(0.0, 4.9),
            em_param[:, :, 2].clamp(-6.0, 6.0),
            em_param[:, :, 3].clamp(-4.5, 4.8),
        ], dim=-1)
        em_full = torch.cat([em_c.reshape(B * M, 4), t_emits_bm], dim=1)

        ub_c = torch.stack([
            ub_param[:, :, 0].clamp(WORLD_X_MIN + 0.55, WORLD_X_MAX - 0.55),
            ub_param[:, :, 1].clamp(WORLD_Y_MIN + 0.55, WORLD_Y_MAX - 0.55),
            ub_param[:, :, 2].clamp(-0.48 * math.pi, 0.48 * math.pi),
            ub_param[:, :, 3].clamp(MIN_RESTITUTION + 0.02, MAX_RESTITUTION - 0.01),
        ], dim=-1)

        seq_bars_bm = ub_c[b_idx, s_idx].reshape(B * M, K_max, 4)
        pred_t, pred_s, pred_vn, arc_pts, exit_pts = _fast_diff_sim_short(
            em_full, seq_bars_bm, step_hls_bm, p_mask_bm, alphas_4, alphas_exit, g, R
        )

        # 1. Exact timing loss across all phrases
        t_err = (pred_t - p_times_bm) * p_mask_f
        loss_time = ((t_err.pow(2) + 0.12 * t_err.abs()).view(B, M * K_max).sum(dim=1)) / mask_denom

        # 2. Keep all hits comfortably inside shared bar half-lengths
        margin_s = torch.relu(pred_s.abs() - 0.72 * step_hls_bm) * p_mask_f
        loss_center = ((margin_s.pow(2) + 0.015 * (pred_s / (step_hls_bm + 1e-4)).pow(2) * p_mask_f).view(B, M * K_max).sum(dim=1)) / mask_denom

        # 3. Strong audible bounces
        loss_vn = ((torch.relu(1.0 - pred_vn).pow(2) * p_mask_f).view(B, M * K_max).sum(dim=1)) / mask_denom

        # 4. Shared bar-bar non-overlap (U x U)
        bx = ub_c[:, :, 0]
        by = ub_c[:, :, 1]
        th = ub_c[:, :, 2]
        ux = torch.cos(th)
        uy = torch.sin(th)

        pts_x = (bx.unsqueeze(-1) + L_u_b.unsqueeze(-1) * offs_3 * ux.unsqueeze(-1)).view(B, U * 3, 1)
        pts_y = (by.unsqueeze(-1) + L_u_b.unsqueeze(-1) * offs_3 * uy.unsqueeze(-1)).view(B, U * 3, 1)
        rx = pts_x - bx.unsqueeze(1)
        ry = pts_y - by.unsqueeze(1)
        sp = (rx * ux.unsqueeze(1) + ry * uy.unsqueeze(1)).clamp(-L_u_b.unsqueeze(1), L_u_b.unsqueeze(1))
        d_bb = torch.sqrt((rx - sp * ux.unsqueeze(1)).pow(2) + (ry - sp * uy.unsqueeze(1)).pow(2) + 1e-8).view(B, U, 3, U)
        loss_bb = (torch.relu(0.28 - d_bb).pow(2) * (~eye_u).float()).sum(dim=(1, 2, 3)) / (U * max(1, U - 1) * 3.0)

        # 5. Flight-arc + post-exit clearance against all non-incident shared bars
        bx_bm = bx.unsqueeze(1).expand(B, M, U).reshape(B * M, 1, U)
        by_bm = by.unsqueeze(1).expand(B, M, U).reshape(B * M, 1, U)
        ux_bm = ux.unsqueeze(1).expand(B, M, U).reshape(B * M, 1, U)
        uy_bm = uy.unsqueeze(1).expand(B, M, U).reshape(B * M, 1, U)

        ap_f = arc_pts.view(B * M, K_max * 4, 2)
        rx_a = ap_f[:, :, 0:1] - bx_bm
        ry_a = ap_f[:, :, 1:2] - by_bm
        sp_a = (rx_a * ux_bm + ry_a * uy_bm).clamp(-L_u_bm.unsqueeze(1), L_u_bm.unsqueeze(1))
        d_ab = torch.sqrt((rx_a - sp_a * ux_bm).pow(2) + (ry_a - sp_a * uy_bm).pow(2) + 1e-8).view(B * M, K_max, 4, U)
        loss_arc = (torch.relu(COLLISION_RADIUS + 0.10 - d_ab).pow(2) * non_inc_bm).view(B, -1).sum(dim=1) / non_inc_denom

        # Exit arc clearance (keeps finished marbles from striking bars after their phrase ends!)
        rx_e = exit_pts[:, :, 0:1] - bx_bm
        ry_e = exit_pts[:, :, 1:2] - by_bm
        sp_e = (rx_e * ux_bm + ry_e * uy_bm).clamp(-L_u_bm.unsqueeze(1), L_u_bm.unsqueeze(1))
        d_ex = torch.sqrt((rx_e - sp_e * ux_bm).pow(2) + (ry_e - sp_e * uy_bm).pow(2) + 1e-8)
        loss_exit = (torch.relu(COLLISION_RADIUS + 0.12 - d_ex).pow(2) * exit_non_self).view(B, -1).sum(dim=1) / (M * 6.0 * max(1, U - 1))

        per_sample = 80.0 * loss_time + 35.0 * loss_center + 4.0 * loss_vn + 55.0 * loss_bb + 55.0 * loss_arc + 35.0 * loss_exit

        with torch.no_grad():
            imp = per_sample < best_loss
            best_loss = torch.where(imp, per_sample, best_loss)
            best_em = torch.where(imp.view(B, 1, 1), em_c, best_em)
            best_ub = torch.where(imp.view(B, 1, 1), ub_c, best_ub)
            # Early stop as soon as at least 3 candidates have converged tightly!
            if step >= 35 and (best_loss < 0.008).sum().item() >= 3:
                break

        per_sample.sum().backward()
        torch.nn.utils.clip_grad_norm_([em_param, ub_param], max_norm=2.5)
        opt.step()
        sched.step()

    return best_em.detach(), best_ub.detach(), best_loss.detach()


def multi_marble_shared_to_contraption(
    em_mat: np.ndarray,        # (M, 4)
    t_emits: List[float],
    ubars_mat: np.ndarray,     # (U, 4)
    slot_pitches: List[int],
) -> Contraption:
    emitters = [
        Emitter(x=float(em_mat[m, 0]), y=float(em_mat[m, 1]), vx=float(em_mat[m, 2]), vy=float(em_mat[m, 3]), t_emit=float(t_emits[m]), voice=m)
        for m in range(em_mat.shape[0])
    ]
    bars = [
        Bar(
            x=float(ubars_mat[u, 0]),
            y=float(ubars_mat[u, 1]),
            theta=float(ubars_mat[u, 2]),
            restitution=float(np.clip(ubars_mat[u, 3], MIN_RESTITUTION, MAX_RESTITUTION)),
            pitch=int(p),
            half_length=pitch_to_half_length(p),
            voice=0,
        )
        for u, p in enumerate(slot_pitches)
    ]
    # voice_isolated=False -> ALL marbles genuinely collide with the EXACT SAME U shared bars!
    return Contraption(emitters=emitters, bars=bars, voice_isolated=False)


def _solve_exact_2bounce_emitter(
    bar_a: Bar,
    bar_b: Bar,
    t1: float,
    t2: float,
    all_bars: List[Bar],
    song_end: float,
    rng: random.Random,
    voice: int = 0,
) -> Optional[Emitter]:
    """
    Analytically computes an exact Newtonian Emitter that:
      1. Strikes shared bar_a at exact timestamp t1,
      2. Rebounds off bar_a under exact reflection (restitution e_a) to strike bar_b at exact t2,
      3. Never clips ANY of the U shared bars before t1, between t1..t2, or AFTER t2 until song_end!
    """
    dt_ab = t2 - t1
    if dt_ab < 0.08 or dt_ab > 1.35:
        return None

    ux_a, uy_a = math.cos(bar_a.theta), math.sin(bar_a.theta)
    nx_a, ny_a = -uy_a, ux_a
    ux_b, uy_b = math.cos(bar_b.theta), math.sin(bar_b.theta)
    nx_b, ny_b = -uy_b, ux_b

    for _ in range(28):
        # Try hitting bar_a on upper face (+n_a if ny_a >= 0 else -n_a) and bar_b on upper face
        sign_a = 1.0 if ny_a >= 0.0 else -1.0
        sign_b = 1.0 if ny_b >= 0.0 else -1.0
        fnx_a, fny_a = sign_a * nx_a, sign_a * ny_a
        fnx_b, fny_b = sign_b * nx_b, sign_b * ny_b

        sa = rng.uniform(-0.45 * bar_a.half_length, 0.45 * bar_a.half_length)
        sb = rng.uniform(-0.45 * bar_b.half_length, 0.45 * bar_b.half_length)

        # Contact centers for marble at t1 and t2
        ha_x = bar_a.x + sa * ux_a + COLLISION_RADIUS * fnx_a
        ha_y = bar_a.y + sa * uy_a + COLLISION_RADIUS * fny_a
        hb_x = bar_b.x + sb * ux_b + COLLISION_RADIUS * fnx_b
        hb_y = bar_b.y + sb * uy_b + COLLISION_RADIUS * fny_b

        # Required outgoing velocity from bar_a to reach bar_b in dt_ab
        vx_out = (hb_x - ha_x) / dt_ab
        vy_out = (hb_y - ha_y - 0.5 * GRAVITY_Y * dt_ab * dt_ab) / dt_ab

        # Outgoing normal component must leave bar_a cleanly (> 0.6 m/s)
        vn_out = vx_out * fnx_a + vy_out * fny_a
        if vn_out < 0.55:
            continue

        # Incoming normal velocity at bar_b must be approaching (> 0.6 m/s)
        vx_in_b = vx_out
        vy_in_b = vy_out + GRAVITY_Y * dt_ab
        vn_in_b = -(vx_in_b * fnx_b + vy_in_b * fny_b)
        if vn_in_b < 0.55:
            continue

        # EXACT inverse reflection at bar_a:
        #   v_out_t = v_in_t,  v_out_n = -e_a * v_in_n  =>  v_in = v_out - (1 + 1/e_a) * vn_out * fn_a
        e_a = bar_a.restitution
        vx_in_a = vx_out - (1.0 + 1.0 / e_a) * vn_out * fnx_a
        vy_in_a = vy_out - (1.0 + 1.0 / e_a) * vn_out * fny_a

        # Propagate backward in time by dt_drop to find emitter (x0, y0, vx0, vy0)!
        dt_drop = min(t1, rng.uniform(0.24, 0.46))
        if dt_drop < 0.14:
            continue
        t_emit = t1 - dt_drop
        vx0 = vx_in_a
        vy0 = vy_in_a - GRAVITY_Y * dt_drop
        x0 = ha_x - vx0 * dt_drop
        y0 = ha_y - vy0 * dt_drop - 0.5 * GRAVITY_Y * dt_drop * dt_drop

        if not (WORLD_X_MIN + 0.4 <= x0 <= WORLD_X_MAX - 0.4 and WORLD_Y_MIN + 0.5 <= y0 <= WORLD_Y_MAX - 0.3):
            continue
        if math.hypot(vx0, vy0) > 10.5:
            continue

        em = Emitter(x=x0, y=y0, vx=vx0, vy=vy0, t_emit=t_emit, voice=voice)
        # 100% blind CCD verification for THIS marble against ALL U shared bars until song_end!
        evs, _ = simulate_ccd(Contraption(emitters=[em], bars=all_bars, voice_isolated=False), t_end=song_end, max_bounces_per_marble=6)
        if (
            len(evs) == 2
            and evs[0].pitch == bar_a.pitch
            and evs[1].pitch == bar_b.pitch
            and abs(evs[0].time - t1) < 0.003
            and abs(evs[1].time - t2) < 0.003
        ):
            return em
    return None


def _solve_exact_1bounce_emitter(
    bar_a: Bar,
    t1: float,
    all_bars: List[Bar],
    song_end: float,
    rng: random.Random,
    voice: int = 0,
) -> Optional[Emitter]:
    """Analytically computes an exact Emitter that strikes shared bar_a at t1 and exits cleanly."""
    ux_a, uy_a = math.cos(bar_a.theta), math.sin(bar_a.theta)
    nx_a, ny_a = -uy_a, ux_a
    sign_a = 1.0 if ny_a >= 0.0 else -1.0
    fnx_a, fny_a = sign_a * nx_a, sign_a * ny_a

    for _ in range(32):
        sa = rng.uniform(-0.45 * bar_a.half_length, 0.45 * bar_a.half_length)
        ha_x = bar_a.x + sa * ux_a + COLLISION_RADIUS * fnx_a
        ha_y = bar_a.y + sa * uy_a + COLLISION_RADIUS * fny_a

        dt_drop = min(t1, rng.uniform(0.24, 0.48))
        if dt_drop < 0.14:
            continue
        t_emit = t1 - dt_drop

        # Aim from above & outward so rebound flies off-screen with zero stray bounces
        out_dir = -1.0 if bar_a.x < 0.0 else 1.0
        x0 = ha_x + rng.uniform(-1.5, 1.5)
        y0 = min(WORLD_Y_MAX - 0.35, ha_y + rng.uniform(0.9, 2.6))
        vx0 = (ha_x - x0) / dt_drop
        vy0 = (ha_y - y0 - 0.5 * GRAVITY_Y * dt_drop * dt_drop) / dt_drop
        # Verify incoming normal speed
        if -(vx0 * fnx_a + (vy0 + GRAVITY_Y * dt_drop) * fny_a) < 1.2:
            continue
        if not (WORLD_X_MIN + 0.4 <= x0 <= WORLD_X_MAX - 0.4):
            continue

        em = Emitter(x=x0, y=y0, vx=vx0, vy=vy0, t_emit=t_emit, voice=voice)
        evs, _ = simulate_ccd(Contraption(emitters=[em], bars=all_bars, voice_isolated=False), t_end=song_end, max_bounces_per_marble=5)
        if len(evs) == 1 and evs[0].pitch == bar_a.pitch and abs(evs[0].time - t1) < 0.003:
            return em
    return None


def solve_shared_bar_instrument(
    score_events: List[ScoreEvent],
    ubars_candidates: np.ndarray,   # (B, U, 4) neural bar layouts from SharedBarSynth-49M!
    slot_pitches: List[int],
    seed: int = 0,
) -> Optional[Tuple[Contraption, Dict]]:
    """
    Fast, 100% blind-CCD-verified Shared-Bar Instrument solver (~80–250 ms!):
      - Evaluates BOTH SharedBarSynth-49M's learned bar layouts AND open Concert-Marimba
        bar racks (all with ONLY U = len(unique pitches) physical bars!).
      - Pairs consecutive notes into exact 2-bounce arcs across the shared bars wherever
        physically clear, with exact 1-bounce strikes for repeated notes (e.g. A4 -> A4),
        verifying ZERO stray post-exit collisions until song_end!
    """
    rng = random.Random(seed + 77)
    ordered = sorted(score_events, key=lambda e: (e.time, e.pitch))
    song_end = ordered[-1].time + 0.35
    U = len(slot_pitches)
    pitch_to_u = {p: u for u, p in enumerate(slot_pitches)}

    # Build candidate shared-bar racks: first try open Concert-Marimba arcs (sorted by pitch!),
    # plus neural layouts from SharedBarSynth-49M!
    candidate_racks: List[Tuple[str, List[Bar]]] = []

    # 1. Open Concert-Marimba racks (sorted left-to-right low->high pitch, clear sky & open floor!)
    sorted_pitches = sorted(slot_pitches)
    for rack_idx in range(4):
        bars_rack: List[Bar] = []
        span_x = min(9.4, max(5.2, U * 1.45))
        for j, p in enumerate(sorted_pitches):
            frac = (j / max(1, U - 1)) - 0.5  # -0.5 .. +0.5
            bx = frac * span_x
            # Graceful arch: slightly higher in middle or shallow V
            if rack_idx % 2 == 0:
                by = -1.65 - 1.1 * (frac * frac) + rng.uniform(-0.15, 0.15)
                # Tilt gently outward so marbles exit cleanly toward edges after 2nd bounce!
                theta = -frac * 0.42 + rng.uniform(-0.08, 0.08)
            else:
                by = -2.2 + 0.8 * abs(frac) + rng.uniform(-0.15, 0.15)
                theta = -frac * 0.35 + rng.uniform(-0.08, 0.08)
            e = rng.uniform(0.78, 1.02)
            bars_rack.append(Bar(x=bx, y=by, theta=theta, restitution=e, pitch=p, half_length=pitch_to_half_length(p), voice=0))
        if check_bars_non_overlapping(bars_rack, min_clearance=0.26):
            candidate_racks.append(("marimba-arc", bars_rack))

    # 2. Neural layouts directly from SharedBarSynth-49M (filtered for non-overlap)
    for bi in range(min(12, ubars_candidates.shape[0])):
        b_list = [
            Bar(
                x=float(ubars_candidates[bi, u, 0]),
                y=float(ubars_candidates[bi, u, 1]),
                theta=float(ubars_candidates[bi, u, 2]),
                restitution=float(np.clip(ubars_candidates[bi, u, 3], MIN_RESTITUTION, MAX_RESTITUTION)),
                pitch=int(slot_pitches[u]),
                half_length=pitch_to_half_length(slot_pitches[u]),
                voice=0,
            )
            for u in range(U)
        ]
        if check_bars_non_overlapping(b_list, min_clearance=0.26):
            candidate_racks.append(("neural-chamber", b_list))

    best_sol: Optional[Tuple[Contraption, Dict]] = None
    best_marbles = 999

    for rack_tag, bars_rack in candidate_racks:
        # Map pitch -> Bar in this rack
        p2b = {b.pitch: b for b in bars_rack}
        emitters: List[Emitter] = []
        k = 0
        ok = True
        while k < len(ordered):
            # Try greedy 2-note bounce chain first (fewer marbles, awesome ricochets!)
            if k + 1 < len(ordered) and ordered[k].pitch != ordered[k + 1].pitch:
                em2 = _solve_exact_2bounce_emitter(
                    p2b[ordered[k].pitch],
                    p2b[ordered[k + 1].pitch],
                    ordered[k].time,
                    ordered[k + 1].time,
                    bars_rack,
                    song_end,
                    rng,
                    voice=len(emitters),
                )
                if em2 is not None:
                    emitters.append(em2)
                    k += 2
                    continue
            # Fallback to exact 1-bounce strike (e.g. for repeated notes A4 -> A4)
            em1 = _solve_exact_1bounce_emitter(
                p2b[ordered[k].pitch],
                ordered[k].time,
                bars_rack,
                song_end,
                rng,
                voice=len(emitters),
            )
            if em1 is not None:
                emitters.append(em1)
                k += 1
            else:
                ok = False
                break

        if not ok:
            continue

        c = Contraption(emitters=emitters, bars=bars_rack, voice_isolated=False)
        rep = verify_contraption_against_score(c, ordered, t_end=song_end)
        if rep["exact_match"] and len(emitters) < best_marbles:
            best_marbles = len(emitters)
            rep["rack_tag"] = rack_tag
            best_sol = (c, rep)
            # If we found an exact solution using <= ceil(N/2)+2 marbles, stop immediately (ultra fast!)
            if best_marbles <= (len(ordered) // 2) + 2:
                break

    return best_sol


def shared_tensors_to_contraption(
    em_vec: np.ndarray,
    ubars_mat: np.ndarray,
    slot_pitches: List[int],
    t_emit: float = 0.0,
) -> Contraption:
    return multi_marble_shared_to_contraption(em_vec[None, :], [t_emit], ubars_mat, slot_pitches)
