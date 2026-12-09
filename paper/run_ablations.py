"""
Strict Apples-to-Apples Paper Ablations for MarbleSynth (RTX 5070 Ti):

Experiment A — Equal-Budget NN vs. Non-NN on 30 Held-Out Arbitrary Scores (Short / Medium / Long):
  1. Non-NN: Cascade Baseline (1 bar/note, no reuse)
  2. Non-NN: Random-Policy Sync-k Beam (exact same 6-tier physics moves & beam, zero NN)
  3. Non-NN: Strong Hand-Crafted Heuristic Sync-k Beam (exact same 6-tier moves, features & budget, zero NN)
  4. NN Only: Raw MarblePilotRL Policy Rollouts (NO beam search, ultra-fast < 1.2s)
  5. OURS:   MarblePilotRL (Policy+Value) + Sync-k Beam (exact same wall-clock budget)

Experiment B — Tight Ultra-Compact Pinball Chambers (32 Held-Out Loops, U=3..7 shared bars, 0 bumpers):
  1. Non-NN: Random-Init + CUDAGraph Polish (64x)
  2. Non-NN: Musical-Prior + CUDAGraph Polish (64x)
  3. OURS:   SharedBarSynth-49M (GRPO-RL) + CUDAGraph Polish (64x)

Experiment C — 6-Tier Exact-CCD Physics Move Ablation (12 Stratified Songs: 4 Short, 4 Med, 4 Long):
  Progressively enables: Cascade -> +Direct -> +Double -> +SelfTrampoline -> +Bank2 -> +Boomerang -> +LMChamber
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from marblesynth.fast_polish import CUDAGraphSharedPolisher
from marblesynth.long_track import synthesize_long_track
from marblesynth.physics import SILENT_PITCH, Contraption, ScoreEvent, verify_contraption_against_score
from marblesynth.rl_env import ActionCandidate, MarblePilotEnv
from marblesynth.rl_pilot import (
    MarblePilotConfig,
    MarblePilotRL,
    _clone_env_beam,
    _obs_batch_to_tensors,
    synthesize_with_rl_pilot,
    synthesize_with_rl_sync_beam,
)
from marblesynth.shared_bar import _sample_chamber_contraption, shared_tensors_to_contraption
from marblesynth.shared_model import SharedBarConfig, SharedBarSynth42M
from paper.benchmark_suite import BenchmarkSong, build_paper_benchmark

RESULTS_DIR = ROOT / "paper" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Non-NN Sync-k Beam Search (EXACT SAME loop & 6-tier physics env as RL Beam!)
# =============================================================================

def _heuristic_score_candidate(ac: ActionCandidate) -> float:
    """Strong hand-crafted physics heuristic using the EXACT same 28-dim candidate features as MarblePilotRL."""
    f = ac.features
    if f is None:
        return 0.0
    # f[5]=min_sep/1.5, f[9]=ex_y/3.5, f[15]=has_match1, f[16]=dist1/6, f[19]=can_reach1,
    # f[20]=has_match2, f[21]=dist2/6, f[24]=(ex_x-mean_x)/6, f[25]=(ex_x-max_x)/4
    return (
        1.8 * float(f[19])         # can directly reach next-next matching bar
        + 0.9 * float(f[15])       # matching bar exists for k+1
        - 0.7 * float(f[16])       # closer matching bar is better
        + 0.5 * float(f[20])       # matching bar exists for k+2
        + 0.85 * float(f[5])       # clean bar separation
        - 0.25 * abs(float(f[9]))  # stay near vertical center (away from floor/ceiling!)
        - 0.20 * abs(float(f[24])) # stay near room center (compact!)
    )


def _heuristic_state_value(env: MarblePilotEnv) -> float:
    """Hand-crafted survival heuristic (mirrors RL Value head V(s) for the 2 survival beam slots)."""
    has_reuse = 1.0 if any(c.bars_saved > 0 for c in env.candidates) else 0.0
    n_opts = len(env.candidates) / 24.0
    y_pen = abs(env.py) / 4.5
    return 4.0 * has_reuse + 3.0 * n_opts - 1.2 * y_pen


def synthesize_non_nn_sync_beam(
    score_events: List[ScoreEvent],
    scorer: str = "heuristic",  # "heuristic" | "random"
    mode: str = "compact",
    beam_width: int = 10,
    branch_k: int = 3,
    seed: int = 0,
    enable_lm: bool = True,
    time_budget_s: float = 10.0,
) -> Optional[Tuple[Contraption, Dict]]:
    """
    Exact non-neural twin of `synthesize_with_rl_sync_beam`:
      - Identical 6-tier exact-CCD `MarblePilotEnv`
      - Identical Synchronous-k bucketing, ancestor-diverse pruning, and 2 survival slots
      - Identical wall-clock budget & speed guard
      - Zero neural network calls!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed * 7919 + 17)
    is_compact = (mode == "compact")
    n_ev = len(score_events)
    if n_ev <= 28:
        beam_width = max(beam_width, 12)

    by_k: Dict[int, List[Tuple[int, MarblePilotEnv]]] = {}
    N = 0
    for i in range(4):
        s_i = seed * 131 + i * 37 + 7
        env = MarblePilotEnv(score_events, mode=mode, seed=s_i, enable_lm_chambers=False)
        env.reset(seed=s_i)
        N = env.N
        if not env.done and env.candidates:
            by_k.setdefault(0, []).append((i, env))

    if not by_k:
        return None

    completed: List[MarblePilotEnv] = []
    use_step_lm = enable_lm and (n_ev <= 32)

    for k_now in range(N):
        raw_bucket = by_k.pop(k_now, [])
        if not raw_bucket:
            continue

        elapsed = time.perf_counter() - t0
        cur_bw = beam_width
        cur_bk = branch_k
        if elapsed > time_budget_s * 0.85:
            cur_bw = max(6, beam_width - 3)
            cur_bk = 2

        if len(raw_bucket) > cur_bw:
            scored_save = []
            scored_surv = []
            for idx_b, (par_id, e) in enumerate(raw_bucket):
                v = _heuristic_state_value(e) if scorer == "heuristic" else float(rng.normal(0.0, 0.25))
                span = (max(b.x for b in e.bars) - min(b.x for b in e.bars)) if e.bars else 0.0
                sc_sv = 22.0 * e.reused_count + 3.5 * e.multi3_count + 0.14 * v - (0.04 * span if is_compact else 0.0)
                scored_save.append((sc_sv, idx_b, par_id, e))
                scored_surv.append((v + 5.0 * e.reused_count, idx_b, par_id, e))
            scored_save.sort(key=lambda x: x[0], reverse=True)
            scored_surv.sort(key=lambda x: x[0], reverse=True)

            picked_ids = set()
            par_counts: Dict[int, int] = {}
            bucket: List[MarblePilotEnv] = []
            for _, idx_b, par_id, e in scored_save:
                if len(bucket) >= max(1, cur_bw - 2):
                    break
                if par_counts.get(par_id, 0) >= 2:
                    continue
                par_counts[par_id] = par_counts.get(par_id, 0) + 1
                picked_ids.add(idx_b)
                bucket.append(e)
            for _, idx_b, par_id, e in scored_surv:
                if len(bucket) >= cur_bw:
                    break
                if idx_b not in picked_ids:
                    picked_ids.add(idx_b)
                    bucket.append(e)
            if len(bucket) < cur_bw:
                for _, idx_b, _par_id, e in scored_save:
                    if len(bucket) >= cur_bw:
                        break
                    if idx_b not in picked_ids:
                        picked_ids.add(idx_b)
                        bucket.append(e)
        else:
            bucket = [e for _, e in raw_bucket]

        for b_i, env in enumerate(bucket):
            n_c = len(env.candidates)
            if n_c == 0:
                continue
            cand_scores = []
            best_step_i = -1
            best_step_l = -1e9
            for ci, ac in enumerate(env.candidates):
                lg = _heuristic_score_candidate(ac) if scorer == "heuristic" else float(rng.normal(0.0, 0.5))
                if ac.bars_saved == 0 and lg > best_step_l:
                    best_step_l = lg
                    best_step_i = ci
                pr = 16.0 * ac.bars_saved + 7.0 * (ac.bars_saved / max(1, ac.k_advance)) + lg
                cand_scores.append((pr, ci))
            cand_scores.sort(reverse=True)

            picks = [ci for _, ci in cand_scores[:cur_bk]]
            if best_step_i >= 0 and best_step_i not in picks:
                picks.append(best_step_i)

            par_tag = k_now * 64 + b_i
            for p_idx, act in enumerate(picks):
                child = _clone_env_beam(env, seed_bump=k_now * 97 + b_i * 13 + p_idx + 1)
                child.enable_lm_chambers = (use_step_lm and b_i < 2 and p_idx == 0)
                _, _, done, info = child.step(act)
                if done and info.get("completed"):
                    completed.append(child)
                elif not done and child.k < N:
                    by_k.setdefault(child.k, []).append((par_tag, child))

    if not completed:
        return None

    completed.sort(
        key=lambda e: (
            e.reused_count,
            e.multi3_count,
            -((max(b.x for b in e.bars) - min(b.x for b in e.bars)) if e.bars else 99.0) if is_compact else 0.0,
        ),
        reverse=True,
    )
    sim_end = completed[0].ordered[-1].time + 0.16
    best_rank = None
    best_out: Optional[Tuple[Contraption, Dict]] = None

    for env in completed[:14]:
        c = env.get_contraption()
        rep = verify_contraption_against_score(c, env.ordered, t_end=sim_end)
        if not rep["exact_match"] or rep["max_err_ms"] > 5.0:
            continue
        n_mus_bars = sum(1 for b in c.bars if b.pitch != SILENT_PITCH)
        reused = max(0, len(env.ordered) - n_mus_bars)
        span = (max(b.x for b in c.bars) - min(b.x for b in c.bars)) if c.bars else 99.0
        rank = (reused + 0.25 * env.multi3_count, -span if is_compact else 0.0, -rep["mae_ms"])
        if best_rank is None or rank > best_rank:
            best_rank = rank
            rep["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            rep["source"] = f"Non-NN {scorer} beam"
            best_out = (c, rep)

    return best_out


# =============================================================================
# Experiment A: 30-Song Held-Out NN vs. Non-NN Equal-Budget Benchmark
# =============================================================================

def run_experiment_a(songs: List[BenchmarkSong], pilot: MarblePilotRL, device: torch.device) -> Dict:
    print("\n" + "=" * 78)
    print("EXPERIMENT A: Equal-Budget NN vs. Non-NN Ablation (30 Held-Out Songs, Compact)")
    print("=" * 78, flush=True)

    budgets = {"short": 3.0, "medium": 6.5, "long": 11.0}
    methods = [
        "Non-NN: Cascade (1 bar/note)",
        "Non-NN: Random Sync-k Beam",
        "Non-NN: Heuristic Sync-k Beam",
        "NN Only: Raw MarblePilotRL (No Beam)",
        "OURS: MarblePilotRL + Sync-k Beam",
    ]

    per_method: Dict[str, List[Dict]] = {m: [] for m in methods}

    for s_idx, song in enumerate(songs):
        evs = song.events
        n_notes = len(evs)
        tb = budgets[song.bucket]
        print(f"[{s_idx+1:2d}/{len(songs)}] {song.song_id:18s} ({song.bucket:6s}, {n_notes:3d}n, {song.n_unique:2d} uniq)", flush=True)

        for m_name in methods:
            t0 = time.perf_counter()
            sol = None
            if m_name.startswith("Non-NN: Cascade"):
                sol = synthesize_long_track(evs, allow_local_reuse=False, seed=0)
            elif m_name.startswith("Non-NN: Random"):
                sol = synthesize_non_nn_sync_beam(evs, scorer="random", mode="compact", seed=0, enable_lm=(n_notes <= 32), time_budget_s=tb)
            elif m_name.startswith("Non-NN: Heuristic"):
                sol = synthesize_non_nn_sync_beam(evs, scorer="heuristic", mode="compact", seed=0, enable_lm=(n_notes <= 32), time_budget_s=tb)
            elif m_name.startswith("NN Only:"):
                sol = synthesize_with_rl_pilot(evs, pilot, device, mode="compact", num_rollouts=12, temperature=0.58, seed=0, time_budget_s=min(2.2, tb))
            else:
                sol = synthesize_with_rl_sync_beam(evs, pilot, device, mode="compact", seed=0, enable_lm=(n_notes <= 32), time_budget_s=tb)
            dt = time.perf_counter() - t0

            if sol is not None and sol[1].get("exact_match") and float(sol[1].get("max_err_ms", 99.0)) <= 5.0:
                c, rep = sol
                n_mus = sum(1 for b in c.bars if b.pitch != SILENT_PITCH)
                saved = max(0, n_notes - n_mus)
                xs = [b.x for b in c.bars]
                span = float(max(xs) - min(xs)) if xs else 0.0
                rec = {
                    "song_id": song.song_id,
                    "bucket": song.bucket,
                    "n_notes": n_notes,
                    "solved": True,
                    "bars": n_mus,
                    "saved": saved,
                    "saved_pct": round(100.0 * saved / max(1, n_notes), 2),
                    "span_m": round(span, 2),
                    "mae_ms": round(float(rep["mae_ms"]), 3),
                    "max_err_ms": round(float(rep["max_err_ms"]), 3),
                    "latency_s": round(dt, 2),
                }
            else:
                rec = {
                    "song_id": song.song_id,
                    "bucket": song.bucket,
                    "n_notes": n_notes,
                    "solved": False,
                    "bars": None,
                    "saved": 0,
                    "saved_pct": 0.0,
                    "span_m": None,
                    "mae_ms": None,
                    "max_err_ms": None,
                    "latency_s": round(dt, 2),
                }
            per_method[m_name].append(rec)

    summary = {}
    for m_name, rows in per_method.items():
        by_b = {}
        for b in ("short", "medium", "long", "all"):
            sub = rows if b == "all" else [r for r in rows if r["bucket"] == b]
            ok = [r for r in sub if r["solved"]]
            by_b[b] = {
                "n_songs": len(sub),
                "solve_pct": round(100.0 * len(ok) / max(1, len(sub)), 1),
                "mean_saved_pct_solved": round(float(np.mean([r["saved_pct"] for r in ok])), 2) if ok else 0.0,
                "mean_saved_pct_all": round(float(np.mean([r["saved_pct"] for r in sub])), 2),
                "mean_span_m": round(float(np.mean([r["span_m"] for r in ok])), 1) if ok else None,
                "mean_mae_ms": round(float(np.mean([r["mae_ms"] for r in ok])), 3) if ok else None,
                "mean_max_err_ms": round(float(np.mean([r["max_err_ms"] for r in ok])), 3) if ok else None,
                "mean_latency_s": round(float(np.mean([r["latency_s"] for r in sub])), 2),
            }
        summary[m_name] = by_b
        a = by_b["all"]
        print(
            f"  {m_name:38s} | solve={a['solve_pct']:5.1f}% | "
            f"saved(solved)={a['mean_saved_pct_solved']:5.2f}% | saved(all)={a['mean_saved_pct_all']:5.2f}% | "
            f"width={str(a['mean_span_m']):>5s}m | mae={str(a['mean_mae_ms']):>5s}ms | lat={a['mean_latency_s']:.2f}s",
            flush=True,
        )

    return {"summary": summary, "per_song": per_method}


# =============================================================================
# Experiment B: Tight Ultra-Compact Pinball Chambers (32 Held-Out Loops)
# =============================================================================

def run_experiment_b(device: torch.device, n_songs: int = 32) -> Dict:
    print("\n" + "=" * 78)
    print("EXPERIMENT B: Tight Ultra-Compact Pinball Chambers (32 Held-Out Loops, U=3..7)")
    print("=" * 78, flush=True)

    npz_path = ROOT / "data" / "musical_loops_val_512.npz"
    if not npz_path.exists():
        npz_path = ROOT / "data" / "shared_val_512.npz"
    d = np.load(npz_path)

    sck = torch.load(ROOT / "checkpoints" / "sharedbar_49m_rl.pt", map_location=device, weights_only=False)
    smod = SharedBarSynth42M(SharedBarConfig(**sck["config"])).to(device)
    smod.load_state_dict(sck["model_state_dict"])
    smod.eval()

    polisher = CUDAGraphSharedPolisher(batch_size=64, device=device)

    songs = []
    for idx in range(min(n_songs, int(d["emitters"].shape[0]))):
        N = int(d["n_notes"][idx])
        U = int(d["n_bars"][idx])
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
        songs.append((times, slots, hls, slot_pitches, target_score))

    def _eval_batch(em_np, ub_np, slot_pitches, target_score):
        sim_end = target_score[-1].time + 0.08
        best_rep = None
        best_rank = (-1, -1, -1.0, -999, -1e9)
        for i in range(em_np.shape[0]):
            c = shared_tensors_to_contraption(em_np[i], ub_np[i], slot_pitches, t_emit=0.0)
            rep = verify_contraption_against_score(c, target_score, t_end=sim_end)
            rank = (1 if rep["exact_match"] else 0, 1 if rep["exact_sequence"] else 0, rep["pitch_accuracy"], -rep["extra_or_missing"], -rep["mae_ms"])
            if best_rep is None or rank > best_rank:
                best_rank = rank
                best_rep = rep
        return best_rep

    methods = [
        "Non-NN: Random-Init + CUDAGraph (64x)",
        "Non-NN: Musical-Prior + CUDAGraph (64x)",
        "OURS: SharedBarSynth-49M-RL + CUDAGraph (64x)",
    ]
    out = {}
    for m_name in methods:
        ex_c = 0
        pitches = []
        maes = []
        lats = []
        for s_idx, (times, slots, hls, slot_pitches, target_score) in enumerate(songs):
            U = len(hls)
            t0 = time.perf_counter()
            slot_t = torch.tensor(slots, device=device, dtype=torch.long)
            hl_t = torch.tensor(hls, device=device, dtype=torch.float32)
            time_t = torch.tensor(times, device=device, dtype=torch.float32)

            if m_name.startswith("Non-NN: Random"):
                g = torch.Generator(device=device).manual_seed(s_idx * 31 + 7)
                em_raw = torch.stack([
                    torch.empty(64, device=device).uniform_(-3.5, 3.5, generator=g),
                    torch.empty(64, device=device).uniform_(1.2, 4.0, generator=g),
                    torch.empty(64, device=device).uniform_(-3.5, 3.5, generator=g),
                    torch.empty(64, device=device).uniform_(-1.5, 2.5, generator=g),
                ], dim=1)
                ub_raw = torch.stack([
                    torch.empty(64, U, device=device).uniform_(-3.8, 3.8, generator=g),
                    torch.empty(64, U, device=device).uniform_(-3.2, 2.2, generator=g),
                    torch.empty(64, U, device=device).uniform_(-1.1, 1.1, generator=g),
                    torch.empty(64, U, device=device).uniform_(0.80, 1.14, generator=g),
                ], dim=-1)
            elif m_name.startswith("Non-NN: Musical"):
                rng_c = random.Random(s_idx * 29 + 3)
                ems = np.zeros((64, 4), dtype=np.float32)
                ubs = np.zeros((64, U, 4), dtype=np.float32)
                i = 0
                while i < 64:
                    c = _sample_chamber_contraption(U, rng_c)
                    if c is None:
                        continue
                    em = c.emitters[0]
                    ems[i] = [em.x, em.y, em.vx, em.vy]
                    for u, b in enumerate(c.bars):
                        ubs[i, u] = [b.x, b.y, b.theta, b.restitution]
                    i += 1
                em_raw = torch.from_numpy(ems).to(device)
                ub_raw = torch.from_numpy(ubs).to(device)
            else:
                em_raw, ub_raw = smod.generate(times, slots, hls, num_candidates=64, temperature=0.92, device=device)

            em_p, ub_p, _ = polisher.polish(em_raw, ub_raw, slot_t, hl_t, time_t, t_emit=0.0, steps=180)
            rep = _eval_batch(em_p.cpu().numpy(), ub_p.cpu().numpy(), slot_pitches, target_score)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lats.append(dt_ms)
            pitches.append(rep["pitch_accuracy"] * 100.0)
            if rep["exact_match"]:
                ex_c += 1
                maes.append(rep["mae_ms"])

        out[m_name] = {
            "n_loops": len(songs),
            "exact_pct": round(100.0 * ex_c / len(songs), 1),
            "pitch_pct": round(float(np.mean(pitches)), 1),
            "mae_ms_exact": round(float(np.mean(maes)), 2) if maes else None,
            "lat_ms": round(float(np.mean(lats)), 1),
        }
        r = out[m_name]
        print(f"  {m_name:46s} | exact={r['exact_pct']:5.1f}% | pitch={r['pitch_pct']:5.1f}% | mae={str(r['mae_ms_exact']):>5s}ms | {r['lat_ms']:.0f}ms", flush=True)

    return out


# =============================================================================
# Experiment C: 6-Tier Exact-CCD Move Primitive Ablation (12 Stratified Songs)
# =============================================================================

def run_experiment_c(songs: List[BenchmarkSong], pilot: MarblePilotRL, device: torch.device) -> Dict:
    print("\n" + "=" * 78)
    print("EXPERIMENT C: 6-Tier Exact-CCD Physics Move Ablation (12 Stratified Songs)")
    print("=" * 78, flush=True)

    # Pick 4 Short + 4 Medium + 4 Long (including iconic tetris_full & grand_coaster_60s)
    subset = (
        [s for s in songs if s.bucket == "short"][:4]
        + [s for s in songs if s.bucket == "medium"][:4]
        + [s for s in songs if s.bucket == "long"][:4]
    )

    tiers = [
        ("T0: Cascade (No Reuse)", set()),
        ("T1: + Direct Reuse", {"reuse"}),
        ("T2: + Double Reuse", {"reuse", "double_reuse"}),
        ("T3: + Self-Trampoline", {"reuse", "double_reuse", "self_trampoline", "self_trampoline_chain"}),
        ("T4: + 2-Hop Bank Shots", {"reuse", "double_reuse", "self_trampoline", "self_trampoline_chain", "bank2_reuse", "bank2_double"}),
        ("T5: + Boomerang Loops", {"reuse", "double_reuse", "self_trampoline", "self_trampoline_chain", "bank2_reuse", "bank2_double", "boomerang"}),
        ("T6: + Static LM Chambers (Full)", {"reuse", "double_reuse", "self_trampoline", "self_trampoline_chain", "bank2_reuse", "bank2_double", "boomerang", "lm_chamber"}),
    ]

    orig_build = MarblePilotEnv._build_candidates
    out = {}
    budgets = {"short": 3.0, "medium": 6.0, "long": 10.0}

    for t_name, allowed in tiers:
        def _filtered_build(self):
            cands = orig_build(self)
            kept = [c for c in cands if c.kind == "step" or c.kind in allowed]
            return kept

        MarblePilotEnv._build_candidates = _filtered_build
        try:
            saved_pcts = []
            spans = []
            solved_c = 0
            for song in subset:
                evs = song.events
                n_notes = len(evs)
                if not allowed:
                    sol = synthesize_long_track(evs, allow_local_reuse=False, seed=0)
                else:
                    sol = synthesize_with_rl_sync_beam(
                        evs, pilot, device, mode="compact", seed=0,
                        enable_lm=("lm_chamber" in allowed and n_notes <= 32),
                        time_budget_s=budgets[song.bucket],
                    )
                if sol is not None and sol[1].get("exact_match") and float(sol[1].get("max_err_ms", 99.0)) <= 5.0:
                    c, _rep = sol
                    solved_c += 1
                    n_mus = sum(1 for b in c.bars if b.pitch != SILENT_PITCH)
                    saved_pcts.append(100.0 * max(0, n_notes - n_mus) / n_notes)
                    xs = [b.x for b in c.bars]
                    spans.append(float(max(xs) - min(xs)) if xs else 0.0)
        finally:
            MarblePilotEnv._build_candidates = orig_build

        out[t_name] = {
            "n_songs": len(subset),
            "solve_pct": round(100.0 * solved_c / len(subset), 1),
            "mean_saved_pct": round(float(np.mean(saved_pcts)), 2) if saved_pcts else 0.0,
            "mean_span_m": round(float(np.mean(spans)), 1) if spans else None,
        }
        r = out[t_name]
        print(f"  {t_name:34s} | solve={r['solve_pct']:5.1f}% | mean_saved={r['mean_saved_pct']:5.2f}% | mean_width={str(r['mean_span_m']):>5s}m", flush=True)

    return out


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ROOT / "checkpoints" / "marble_pilot_rl.pt", map_location=device, weights_only=False)
    pilot = MarblePilotRL(MarblePilotConfig(**ck["config"])).to(device)
    pilot.load_state_dict(ck["model_state_dict"])
    pilot.eval()

    songs = build_paper_benchmark()
    res_b = run_experiment_b(device, n_songs=32)
    res_a = run_experiment_a(songs, pilot, device)
    res_c = run_experiment_c(songs, pilot, device)

    payload = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "experiment_a_arbitrary_scores": res_a,
        "experiment_b_tight_chambers": res_b,
        "experiment_c_tier_ablation": res_c,
    }
    out_path = RESULTS_DIR / "ablations.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full ablation results to {out_path} in {payload['elapsed_sec']}s!")


if __name__ == "__main__":
    main()
