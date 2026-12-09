"""
Train MarblePilotRL (Option A) with Online PPO + GAE on Exact-CCD Physics.

Trains ONE unified Cross-Attention Pointer Policy + Value Net for BOTH:
  - `Shared` mode (short & long songs: flowing coaster + heavy multi-hit bar reuse)
  - `Compact` mode (short & long songs: tight spatial folding + maximum bar reuse!)

Evaluates BEFORE RL vs AFTER RL on:
  - Full short songs (`tetris`, `interstellar`, `fur_elise`) in Compact & Shared
  - Long songs (`tetris_full` 38s, `grand_coaster_60s` 60s) in Shared & Compact
  - Unseen held-out melodies (12 never-seen-in-training melodies)

Saves best checkpoint to `checkpoints/marble_pilot_rl.pt`.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from marblesynth.midi_utils import BUILTIN_MELODIES
from marblesynth.physics import ScoreEvent
from marblesynth.rl_env import MarblePilotEnv
from marblesynth.rl_pilot import (
    MarblePilotConfig,
    MarblePilotRL,
    _obs_batch_to_tensors,
    synthesize_with_rl_pilot,
)


def sample_procedural_melody(rng: np.random.Generator, n_notes: int) -> List[ScoreEvent]:
    """Generates rich musical melodies with motifs (ABA, ABAB, ABCA, scales, leaps & pauses)."""
    scales = [
        [60, 62, 64, 65, 67, 69, 71, 72, 74, 76],  # C major
        [57, 59, 60, 62, 64, 65, 67, 69, 71, 72, 74, 76],  # A minor
        [62, 64, 65, 67, 69, 70, 72, 74, 76, 77],  # D minor
        [64, 66, 67, 69, 71, 72, 74, 76, 78, 79],  # E minor
    ]
    scale = scales[int(rng.integers(0, len(scales)))]
    base_dt = float(rng.choice([0.21, 0.23, 0.26, 0.30, 0.34]))

    pitches: List[int] = []
    dts: List[float] = []
    while len(pitches) < n_notes:
        kind = int(rng.integers(0, 5))
        idx0 = int(rng.integers(1, len(scale) - 3))
        if kind == 0:
            # ABAB / ABABA alternating motif (like Interstellar / Fur Elise)
            a, b = scale[idx0], scale[min(len(scale) - 1, idx0 + int(rng.choice([1, 2, 3, 4])))]
            if a == b:
                b = scale[max(0, idx0 - 1)]
            seq = [a, b, a, b, a][: int(rng.integers(4, 6))]
        elif kind == 1:
            # ABCA / ABCABC arpeggio loop (like Bach / Tetris)
            a = scale[idx0]
            b = scale[min(len(scale) - 1, idx0 + 2)]
            c = scale[min(len(scale) - 1, idx0 + 4)]
            seq = [a, b, c, a, b, c][: int(rng.integers(4, 7))]
        elif kind == 2:
            # ABA / ABCBA palindrome
            a, b, c = scale[idx0], scale[idx0 + 1], scale[min(len(scale) - 1, idx0 + 2)]
            seq = [a, b, c, b, a] if rng.random() < 0.5 else [a, b, a]
        elif kind == 3:
            # Scale run + return
            seq = [scale[min(len(scale) - 1, max(0, idx0 + d))] for d in (0, 1, 2, 1, 0)]
        else:
            # Varied melodic phrase
            seq = [scale[int(rng.integers(0, len(scale)))] for _ in range(4)]

        for p in seq:
            if len(pitches) >= n_notes:
                break
            if pitches and pitches[-1] == p:
                p = scale[(scale.index(p) + 1) % len(scale)]
            pitches.append(p)
            # Mix fast 8th notes, quarter notes, and occasional big 0.9..1.25s phrase pauses!
            r = float(rng.random())
            if r < 0.68:
                dts.append(base_dt)
            elif r < 0.90:
                dts.append(base_dt * 2.0)
            elif r < 0.97:
                dts.append(base_dt * 1.5)
            else:
                dts.append(min(1.28, base_dt * 4.0))

    evs: List[ScoreEvent] = []
    t = 0.45
    for i, p in enumerate(pitches):
        evs.append(ScoreEvent(time=round(t, 4), pitch=p, velocity=0.82, voice=0))
        t += dts[i]
    return evs


def build_heldout_suite() -> List[Tuple[str, List[ScoreEvent], str]]:
    rng = np.random.default_rng(20261209)
    suite: List[Tuple[str, List[ScoreEvent], str]] = []
    for i in range(6):
        evs = sample_procedural_melody(rng, 22)
        suite.append((f"unseen_22n_{i}", evs, "compact"))
        suite.append((f"unseen_22n_{i}", evs, "shared"))
    for i in range(4):
        evs = sample_procedural_melody(rng, 52)
        suite.append((f"unseen_52n_{i}", evs, "shared"))
        suite.append((f"unseen_52n_{i}", evs, "compact"))
    return suite


@torch.no_grad()
def evaluate_suite(
    model: MarblePilotRL,
    device: torch.device,
    heldout: List[Tuple[str, List[ScoreEvent], str]],
    tag: str,
) -> Dict[str, float]:
    model.eval()
    # 1. Held-out unseen melodies (12 short + 8 long)
    ho_comp = 0
    ho_reused_sh: List[float] = []
    ho_reused_cp: List[float] = []
    ho_span_cp: List[float] = []
    for i, (name, evs, mode) in enumerate(heldout):
        res = synthesize_with_rl_pilot(evs, model, device, mode=mode, num_rollouts=8, temperature=0.65, seed=100 + i, time_budget_s=1.2)
        if res is not None:
            c, rep = res
            ho_comp += 1
            reused = max(0, len(evs) - len(c.bars))
            span = (max(b.x for b in c.bars) - min(b.x for b in c.bars)) if c.bars else 0.0
            if mode == "compact":
                ho_reused_cp.append(reused / len(evs))
                ho_span_cp.append(span)
            else:
                ho_reused_sh.append(reused / len(evs))

    # 2. Iconic showcase songs (short + long, both modes!)
    showcase = [
        ("tetris", "compact"),
        ("interstellar", "compact"),
        ("fur_elise", "compact"),
        ("tetris_full", "shared"),
        ("tetris_full", "compact"),
        ("grand_coaster_60s", "shared"),
        ("grand_coaster_60s", "compact"),
    ]
    print(f"\n=== [{tag}] HELD-OUT: comp={ho_comp}/{len(heldout)} | shared_reuse={100*np.mean(ho_reused_sh) if ho_reused_sh else 0:.1f}% | compact_reuse={100*np.mean(ho_reused_cp) if ho_reused_cp else 0:.1f}% (span={np.mean(ho_span_cp) if ho_span_cp else 0:.1f}m) ===")
    total_sh_reused = 0
    for mid, mode in showcase:
        evs = BUILTIN_MELODIES[mid]["events"]
        nr = 12 if len(evs) <= 30 else 10
        tb = 1.4 if len(evs) <= 30 else 2.2
        res = synthesize_with_rl_pilot(evs, model, device, mode=mode, num_rollouts=nr, temperature=0.68, seed=0, time_budget_s=tb)
        if res is None:
            print(f"  {mid:18s} {mode:7s}: FAILED")
        else:
            c, rep = res
            reused = max(0, len(evs) - len(c.bars))
            span = (max(b.x for b in c.bars) - min(b.x for b in c.bars)) if c.bars else 0.0
            total_sh_reused += reused
            print(f"  {mid:18s} {mode:7s}: EXACT={rep['exact_match']} mae={rep['mae_ms']:.2f}ms bars={len(c.bars)}/{len(evs)} reused={reused} ({100*reused/len(evs):.1f}%) span={span:.1f}m dt={rep['latency_ms']:.0f}ms")
    return {
        "ho_comp_rate": ho_comp / max(1, len(heldout)),
        "ho_sh_reuse": float(np.mean(ho_reused_sh)) if ho_reused_sh else 0.0,
        "ho_cp_reuse": float(np.mean(ho_reused_cp)) if ho_reused_cp else 0.0,
        "showcase_reused": float(total_sh_reused),
    }


def collect_rollouts(
    model: MarblePilotRL,
    device: torch.device,
    rng: np.random.Generator,
    n_envs: int,
    update_idx: int,
    total_updates: int,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    model.eval()
    prog = update_idx / max(1, total_updates - 1)
    builtin_keys = [k for k, v in BUILTIN_MELODIES.items() if len(v["events"]) <= 30]

    envs: List[MarblePilotEnv] = []
    for i in range(n_envs):
        mode = "compact" if (i % 2 == 0) else "shared"
        if rng.random() < 0.20:
            # 20% built-in slices for real musical rhythm exposure
            if rng.random() < 0.5:
                evs = BUILTIN_MELODIES[builtin_keys[int(rng.integers(0, len(builtin_keys)))]]["events"]
            else:
                full = BUILTIN_MELODIES["grand_coaster_60s" if rng.random() < 0.5 else "tetris_full"]["events"]
                max_len = int(20 + 48 * prog)
                ln = min(len(full), int(rng.integers(18, max(20, max_len))))
                st_i = int(rng.integers(0, max(1, len(full) - ln + 1)))
                evs = full[st_i : st_i + ln]
        else:
            # 80% fresh procedural melodies with curriculum length 16..72!
            lo_n = 14
            hi_n = int(26 + 48 * prog)
            n_notes = int(rng.integers(lo_n, hi_n + 1))
            evs = sample_procedural_melody(rng, n_notes)
        envs.append(MarblePilotEnv(evs, mode=mode, seed=int(rng.integers(0, 1_000_000)), enable_lm_chambers=False))

    obs_list = [e.reset() for e in envs]
    # Per-env trajectories
    ep_st: List[List[np.ndarray]] = [[] for _ in range(n_envs)]
    ep_la: List[List[np.ndarray]] = [[] for _ in range(n_envs)]
    ep_cf: List[List[np.ndarray]] = [[] for _ in range(n_envs)]
    ep_cm: List[List[np.ndarray]] = [[] for _ in range(n_envs)]
    ep_act: List[List[int]] = [[] for _ in range(n_envs)]
    ep_logp: List[List[float]] = [[] for _ in range(n_envs)]
    ep_val: List[List[float]] = [[] for _ in range(n_envs)]
    ep_rew: List[List[float]] = [[] for _ in range(n_envs)]

    with torch.no_grad():
        while True:
            active = [i for i, e in enumerate(envs) if not e.done]
            if not active:
                break
            st, la, cf, cm = _obs_batch_to_tensors([obs_list[i] for i in active], device)
            logits, vals = model(st, la, cf, cm)
            dist = torch.distributions.Categorical(logits=logits)
            acts = dist.sample()
            logps = dist.log_prob(acts)

            acts_l = acts.cpu().tolist()
            logps_l = logps.cpu().tolist()
            vals_l = vals.cpu().tolist()

            for i, a, lp, v in zip(active, acts_l, logps_l, vals_l):
                o = obs_list[i]
                ep_st[i].append(o["state"])
                ep_la[i].append(o["lookahead"])
                ep_cf[i].append(o["cand_feat"])
                ep_cm[i].append(o["cand_mask"])
                ep_act[i].append(a)
                ep_logp[i].append(lp)
                ep_val[i].append(v)

                nxt_o, rew, done, _info = envs[i].step(a)
                ep_rew[i].append(rew)
                obs_list[i] = nxt_o

    # Compute GAE returns & advantages per episode
    gamma, lam = 0.96, 0.92
    all_st, all_la, all_cf, all_cm = [], [], [], []
    all_act, all_logp, all_ret, all_adv = [], [], [], []
    comp_cnt = 0
    reused_list = []
    rew_sums = []

    for i in range(n_envs):
        T = len(ep_rew[i])
        if T == 0:
            continue
        rews = ep_rew[i]
        vals = ep_val[i]
        advs = [0.0] * T
        gae = 0.0
        for t in range(T - 1, -1, -1):
            next_v = vals[t + 1] if (t + 1 < T) else 0.0
            delta = rews[t] + gamma * next_v - vals[t]
            gae = delta + gamma * lam * gae
            advs[t] = gae
        rets = [advs[t] + vals[t] for t in range(T)]

        all_st.extend(ep_st[i])
        all_la.extend(ep_la[i])
        all_cf.extend(ep_cf[i])
        all_cm.extend(ep_cm[i])
        all_act.extend(ep_act[i])
        all_logp.extend(ep_logp[i])
        all_ret.extend(rets)
        all_adv.extend(advs)

        if envs[i].k >= envs[i].N:
            comp_cnt += 1
        reused_list.append(envs[i].reused_count / max(1, envs[i].N))
        rew_sums.append(sum(rews))

    adv_t = torch.tensor(all_adv, dtype=torch.float32, device=device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)

    batch = {
        "state": torch.from_numpy(np.stack(all_st)).to(device),
        "lookahead": torch.from_numpy(np.stack(all_la)).to(device),
        "cand_feat": torch.from_numpy(np.stack(all_cf)).to(device),
        "cand_mask": torch.from_numpy(np.stack(all_cm)).to(device),
        "action": torch.tensor(all_act, dtype=torch.long, device=device),
        "old_logp": torch.tensor(all_logp, dtype=torch.float32, device=device),
        "ret": torch.tensor(all_ret, dtype=torch.float32, device=device),
        "adv": adv_t,
    }
    stats = {
        "steps": len(all_act),
        "comp_rate": comp_cnt / max(1, n_envs),
        "avg_reuse_pct": 100.0 * float(np.mean(reused_list)),
        "avg_return": float(np.mean(rew_sums)),
    }
    return batch, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", type=str, default="", help="Optional checkpoint path to warm-start from")
    ap.add_argument("--updates", type=int, default=90, help="Number of PPO updates")
    ap.add_argument("--lr", type=float, default=3.5e-4, help="Peak learning rate")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    cfg = MarblePilotConfig()
    model = MarblePilotRL(cfg).to(device)
    print(f"[TrainPilotRL] MarblePilotRL ({model.count_parameters()/1e6:.2f}M params) on {device}")

    heldout = build_heldout_suite()
    best_score = -1e9
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        before_metrics = ck.get("before_metrics")
        print(f"[TrainPilotRL] Warm-started from {args.resume} (prev update={ck.get('rl_update')})")
        ev0 = evaluate_suite(model, device, heldout, tag="Stage 2 Start")
        best_score = 100.0 * ev0["ho_comp_rate"] + 250.0 * (ev0["ho_sh_reuse"] + ev0["ho_cp_reuse"]) + ev0["showcase_reused"]
    else:
        # Evaluate BEFORE RL (random untrained policy baseline!)
        before_metrics = evaluate_suite(model, device, heldout, tag="BEFORE RL (Step 0)")

    total_updates = args.updates
    n_envs = 32
    ppo_epochs = 4
    mb_size = 256
    clip_eps = 0.20

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_updates, eta_min=2.5e-5)

    os.makedirs("checkpoints", exist_ok=True)
    best_path = os.path.join("checkpoints", "marble_pilot_rl.pt")

    for upd in range(1, total_updates + 1):
        t_u = time.perf_counter()
        batch, stats = collect_rollouts(model, device, rng, n_envs=n_envs, update_idx=upd - 1, total_updates=total_updates)
        ent_coef = 0.040 * (1.0 - 0.80 * (upd / total_updates))

        model.train()
        N_s = batch["action"].shape[0]
        idx_all = torch.arange(N_s, device=device)
        pg_losses, vf_losses, ents = [], [], []

        for _ep in range(ppo_epochs):
            perm = idx_all[torch.randperm(N_s, device=device)]
            for s in range(0, N_s, mb_size):
                mb = perm[s : s + mb_size]
                logits, vals = model(
                    batch["state"][mb],
                    batch["lookahead"][mb],
                    batch["cand_feat"][mb],
                    batch["cand_mask"][mb],
                )
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(batch["action"][mb])
                ent = dist.entropy().mean()

                ratio = torch.exp((new_logp - batch["old_logp"][mb]).clamp(-5.0, 5.0))
                adv = batch["adv"][mb]
                s1 = ratio * adv
                s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                pg_loss = -torch.min(s1, s2).mean()
                vf_loss = F.smooth_l1_loss(vals, batch["ret"][mb])
                loss = pg_loss + 0.35 * vf_loss - ent_coef * ent

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                ents.append(float(ent.item()))

        sched.step()
        dt_u = time.perf_counter() - t_u
        if upd % 5 == 0 or upd == 1:
            print(
                f"[Upd {upd:02d}/{total_updates}] comp={100*stats['comp_rate']:5.1f}% "
                f"reuse={stats['avg_reuse_pct']:4.1f}% ret={stats['avg_return']:6.1f} "
                f"steps={stats['steps']:4d} ent={np.mean(ents):.2f} lr={sched.get_last_lr()[0]:.1e} ({dt_u:.2f}s)"
            )

        if upd in (25, 50, total_updates):
            ev = evaluate_suite(model, device, heldout, tag=f"RL Step {upd}")
            sc = 100.0 * ev["ho_comp_rate"] + 250.0 * (ev["ho_sh_reuse"] + ev["ho_cp_reuse"]) + ev["showcase_reused"]
            if sc > best_score:
                best_score = sc
                torch.save(
                    {
                        "config": asdict(cfg),
                        "model_state_dict": model.state_dict(),
                        "rl_update": upd,
                        "metrics": ev,
                        "before_metrics": before_metrics,
                    },
                    best_path,
                )
                print(f"  -> Saved new BEST MarblePilotRL to {best_path} (score={sc:.1f})")

    print(f"\n[TrainPilotRL] Finished {total_updates} PPO updates in {time.perf_counter() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
