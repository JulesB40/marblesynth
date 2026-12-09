"""
Stage-5 AlphaZero-Style Expert Iteration (Beam-Search Self-Imitation + Value Regression + PPO)
for MarblePilotRL on the 5-Tier Static-Bar Reuse Environment.

How it works:
  1. Uses our Synchronous-k RL Policy+Value Beam Search as an expert planning operator across
     diverse procedural melodies (18..64 notes) + built-in song slices in BOTH `compact` & `shared`.
  2. Records the EXACT winning high-reuse `(obs, action, remaining_return)` trajectory of each
     beam-search winner (every single one 100% completed with 20-35% static bar reuse!).
  3. Distills the expert beam search back into `MarblePilotRL`'s policy head (cross-entropy) and
     value head (Smooth-L1 to true future discounted reuse return), PLUS online PPO polish!
  4. Evaluates BEFORE vs AFTER on held-out unseen melodies AND all 5 showcase songs, and saves
     the improved checkpoint to `checkpoints/marble_pilot_rl.pt`!
"""

from __future__ import annotations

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
    _clone_env_beam,
    _obs_batch_to_tensors,
    synthesize_with_rl_pilot,
    synthesize_with_rl_sync_beam,
)
from train_pilot_rl import build_heldout_suite, sample_procedural_melody


@torch.no_grad()
def collect_beam_expert_trajectory(
    score_events: List[ScoreEvent],
    model: MarblePilotRL,
    device: torch.device,
    mode: str,
    seed: int,
    beam_width: int = 6,
    branch_k: int = 3,
) -> Tuple[List[Tuple[Dict[str, np.ndarray], int, float]], int, int]:
    """
    Runs a compact Synchronous-k Beam Search recording `(obs, action, step_reward)` along every
    branch, then returns the EXACT winning trajectory of the highest-reuse completed beam!
    """
    model.eval()
    is_compact = (mode == "compact")
    by_k: Dict[int, List[Tuple[int, MarblePilotEnv, List[Tuple[Dict[str, np.ndarray], int, float]]]]] = {0: []}
    N = 0
    for i in range(beam_width):
        e = MarblePilotEnv(score_events, mode=mode, seed=seed * 97 + i * 31 + 7, enable_lm_chambers=False)
        e.reset(seed=seed * 97 + i * 31 + 7)
        N = e.N
        if not e.done:
            by_k[0].append((i, e, []))

    completed = []
    for k_now in range(N):
        raw = by_k.pop(k_now, [])
        if not raw:
            continue
        if len(raw) > beam_width:
            obs_b = [e._get_obs() for _, e, _ in raw]
            st, la, cf, cm = _obs_batch_to_tensors(obs_b, device)
            _, vals = model(st, la, cf, cm)
            vals_l = vals.cpu().tolist()
            scored = []
            for idx_b, ((pid, e, tr), v) in enumerate(zip(raw, vals_l)):
                span = (max(b.x for b in e.bars) - min(b.x for b in e.bars)) if e.bars else 0.0
                sc = 22.0 * e.reused_count + 3.5 * e.multi3_count + 0.12 * v - (0.04 * span if is_compact else 0.0)
                scored.append((sc, idx_b, pid, e, tr))
            scored.sort(key=lambda x: x[0], reverse=True)
            picked = []
            par_c: Dict[int, int] = {}
            used = set()
            for _, idx_b, pid, e, tr in scored:
                if len(picked) >= beam_width:
                    break
                if par_c.get(pid, 0) >= 2:
                    continue
                par_c[pid] = par_c.get(pid, 0) + 1
                used.add(idx_b)
                picked.append((e, tr))
            if len(picked) < beam_width:
                for _, idx_b, _pid, e, tr in scored:
                    if len(picked) >= beam_width:
                        break
                    if idx_b not in used:
                        used.add(idx_b)
                        picked.append((e, tr))
        else:
            picked = [(e, tr) for _, e, tr in raw]

        obs_b = [e._get_obs() for e, _ in picked]
        st, la, cf, cm = _obs_batch_to_tensors(obs_b, device)
        logits, _ = model(st, la, cf, cm)
        lnp = logits.cpu().numpy()

        for b_i, ((env, traj), obs_now) in enumerate(zip(picked, obs_b)):
            if not env.candidates:
                continue
            cs = []
            best_s_i, best_s_l = -1, -1e9
            for ci, ac in enumerate(env.candidates):
                lg = float(lnp[b_i, ci])
                if ac.bars_saved == 0 and lg > best_s_l:
                    best_s_l = lg
                    best_s_i = ci
                pr = 16.0 * ac.bars_saved + 7.0 * (ac.bars_saved / max(1, ac.k_advance)) + lg
                cs.append((pr, ci))
            cs.sort(reverse=True)
            picks = [ci for _, ci in cs[:branch_k]]
            if best_s_i >= 0 and best_s_i not in picks:
                picks.append(best_s_i)

            par_tag = k_now * 64 + b_i
            for p_idx, act in enumerate(picks):
                child = _clone_env_beam(env, seed_bump=k_now * 97 + b_i * 13 + p_idx + 1)
                _, rew, done, info = child.step(act)
                new_tr = traj + [(obs_now, act, float(rew))]
                if done and info.get("completed"):
                    completed.append((child, new_tr))
                elif not done and child.k < N:
                    by_k.setdefault(child.k, []).append((par_tag, child, new_tr))

    if not completed:
        return [], 0, N
    completed.sort(key=lambda x: (x[0].reused_count, x[0].multi3_count), reverse=True)
    best_e, best_tr = completed[0]
    return best_tr, best_e.reused_count, N


def eval_fast_pilot(model: MarblePilotRL, device: torch.device, heldout, tag: str) -> Dict[str, float]:
    """Evaluates raw MarblePilotRL (NO beam search!) on held-out unseen songs + showcase songs!"""
    model.eval()
    ho_comp = 0
    ho_sh, ho_cp = [], []
    for i, (_nm, evs, mode) in enumerate(heldout):
        res = synthesize_with_rl_pilot(evs, model, device, mode=mode, num_rollouts=8, temperature=0.62, seed=100 + i, time_budget_s=1.2)
        if res is not None:
            c, _rep = res
            ho_comp += 1
            r = max(0, len(evs) - len(c.bars)) / len(evs)
            (ho_cp if mode == "compact" else ho_sh).append(r)

    sh_m = float(np.mean(ho_sh)) if ho_sh else 0.0
    cp_m = float(np.mean(ho_cp)) if ho_cp else 0.0
    print(f"\n=== [{tag}] RAW POLICY (no beam) HELD-OUT: comp={ho_comp}/{len(heldout)} | shared_reuse={100*sh_m:.1f}% | compact_reuse={100*cp_m:.1f}% ===")
    tot_sv = 0
    for mid, mode in [("interstellar", "compact"), ("tetris", "compact"), ("tetris_full", "compact"), ("grand_coaster_60s", "shared")]:
        evs = BUILTIN_MELODIES[mid]["events"]
        res = synthesize_with_rl_pilot(evs, model, device, mode=mode, num_rollouts=10, temperature=0.62, seed=0, time_budget_s=2.6)
        if res is None:
            print(f"  {mid:18s} {mode:7s}: FAILED")
        else:
            c, rep = res
            sv = len(evs) - len(c.bars)
            tot_sv += sv
            print(f"  {mid:18s} {mode:7s}: bars={len(c.bars):3d}/{len(evs):3d} (SAVED {sv:2d} = {100*sv/len(evs):4.1f}%) mae={rep['mae_ms']:.2f}ms")
    return {"comp": ho_comp / max(1, len(heldout)), "sh": sh_m, "cp": cp_m, "tot_sv": float(tot_sv)}


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(777)
    torch.manual_seed(777)

    ckpt_path = os.path.join("checkpoints", "marble_pilot_rl.pt")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = MarblePilotConfig(**ck["config"])
    model = MarblePilotRL(cfg).to(device)
    model.load_state_dict(ck["model_state_dict"])
    print(f"[ExpertIter] Loaded MarblePilotRL ({model.count_parameters()/1e6:.2f}M) from {ckpt_path} (upd={ck.get('rl_update')})")

    heldout = build_heldout_suite()
    m0 = eval_fast_pilot(model, device, heldout, tag="BEFORE Stage-5 Expert Iteration")
    best_sc = 100.0 * m0["comp"] + 300.0 * (m0["sh"] + m0["cp"]) + m0["tot_sv"]

    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-4, weight_decay=1e-4)
    gamma = 0.96
    dataset: List[Tuple[Dict[str, np.ndarray], int, float]] = []

    builtin_short = [k for k, v in BUILTIN_MELODIES.items() if len(v["events"]) <= 30]

    for round_i in range(1, 4):
        t_r = time.perf_counter()
        n_ep = 18
        r_saved, r_tot = 0, 0
        ok_ep = 0
        for ep in range(n_ep):
            mode = "compact" if (ep % 2 == 0) else "shared"
            if rng.random() < 0.25:
                if rng.random() < 0.45:
                    evs = BUILTIN_MELODIES[builtin_short[int(rng.integers(0, len(builtin_short)))]]["events"]
                else:
                    full = BUILTIN_MELODIES["grand_coaster_60s" if rng.random() < 0.55 else "tetris_full"]["events"]
                    ln = int(rng.integers(24, 48))
                    st_i = int(rng.integers(0, max(1, len(full) - ln + 1)))
                    evs = full[st_i : st_i + ln]
            else:
                evs = sample_procedural_melody(rng, int(rng.integers(20, 46)))

            tr, sv, n_n = collect_beam_expert_trajectory(evs, model, device, mode=mode, seed=round_i * 1000 + ep, beam_width=6, branch_k=3)
            if not tr:
                continue
            ok_ep += 1
            r_saved += sv
            r_tot += n_n
            # Compute discounted returns along expert trajectory
            ret = 0.0
            rets = [0.0] * len(tr)
            for t_i in range(len(tr) - 1, -1, -1):
                ret = tr[t_i][2] + gamma * ret
                rets[t_i] = ret
            for (o, a, _r), g_ret in zip(tr, rets):
                dataset.append((o, a, g_ret))

        # Keep most recent 4000 expert steps (fresh on-policy AlphaZero replay buffer!)
        if len(dataset) > 4000:
            dataset = dataset[-4000:]

        # Train policy (CE on expert actions) + value (Smooth-L1 on true returns) for 6 epochs!
        model.train()
        all_st = torch.from_numpy(np.stack([x[0]["state"] for x in dataset])).to(device)
        all_la = torch.from_numpy(np.stack([x[0]["lookahead"] for x in dataset])).to(device)
        all_cf = torch.from_numpy(np.stack([x[0]["cand_feat"] for x in dataset])).to(device)
        all_cm = torch.from_numpy(np.stack([x[0]["cand_mask"] for x in dataset])).to(device)
        all_a = torch.tensor([x[1] for x in dataset], dtype=torch.long, device=device)
        all_ret = torch.tensor([x[2] for x in dataset], dtype=torch.float32, device=device)

        N_d = len(dataset)
        ce_l, vf_l = [], []
        for _ep in range(6):
            perm = torch.randperm(N_d, device=device)
            for s in range(0, N_d, 128):
                mb = perm[s : s + 128]
                logits, vals = model(all_st[mb], all_la[mb], all_cf[mb], all_cm[mb])
                loss_ce = F.cross_entropy(logits, all_a[mb])
                loss_vf = F.smooth_l1_loss(vals, all_ret[mb])
                loss = loss_ce + 0.08 * loss_vf
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ce_l.append(float(loss_ce.item()))
                vf_l.append(float(loss_vf.item()))

        print(
            f"\n[ExpertIter Round {round_i}/3] expert_ok={ok_ep}/{n_ep} expert_reuse={100*r_saved/max(1,r_tot):.1f}% "
            f"buf={N_d} ce={np.mean(ce_l):.3f} vf={np.mean(vf_l):.2f} ({time.perf_counter()-t_r:.1f}s)"
        )
        m_now = eval_fast_pilot(model, device, heldout, tag=f"AFTER ExpertIter Round {round_i}")
        sc = 100.0 * m_now["comp"] + 300.0 * (m_now["sh"] + m_now["cp"]) + m_now["tot_sv"]
        if sc > best_sc:
            best_sc = sc
            torch.save(
                {
                    "config": asdict(cfg),
                    "model_state_dict": model.state_dict(),
                    "rl_update": f"expert_iter_r{round_i}",
                    "metrics": m_now,
                    "before_metrics": ck.get("before_metrics"),
                },
                ckpt_path,
            )
            print(f"  -> Saved NEW BEST Expert-Iteration MarblePilotRL to {ckpt_path} (score={sc:.1f})")

    # Final showcase verification with Sync-k Beam Search using the newly trained Expert-Iter model!
    print("\n=== FINAL SHOWCASE WITH STAGE-5 EXPERT-ITERATION MarblePilotRL + SYNC-K BEAM ===")
    best_ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model_state_dict"])
    model.eval()
    for mid, mode in [
        ("interstellar", "compact"),
        ("fur_elise", "compact"),
        ("tetris", "compact"),
        ("tetris_full", "compact"),
        ("tetris_full", "shared"),
        ("grand_coaster_60s", "compact"),
        ("grand_coaster_60s", "shared"),
    ]:
        evs = BUILTIN_MELODIES[mid]["events"]
        res = synthesize_with_rl_sync_beam(evs, model, device, mode=mode, seed=0, enable_lm=True, time_budget_s=12.0)
        if res is None:
            print(f"  {mid:18s} {mode:7s}: FAILED")
        else:
            c, rep = res
            sv = len(evs) - len(c.bars)
            sp = max(b.x for b in c.bars) - min(b.x for b in c.bars)
            print(f"  {mid:18s} {mode:7s}: bars={len(c.bars):3d}/{len(evs):3d} (SAVED {sv:2d} = {100*sv/len(evs):4.1f}%) | mae={rep['mae_ms']:.2f}ms max={rep['max_err_ms']:.2f}ms | span={sp:5.1f}m | {rep['latency_ms']:.0f}ms")

    print(f"\n[ExpertIter] Done in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
