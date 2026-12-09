"""
Train SharedBarSynth-49M v2 on 32,000 verified 1-Marble Shared-Bar Musical Loops
(16,000 cached general chambers + 16,000 new musical-loop pendulum/arpeggio/mirror chambers)
with live CUDA-Graph 1-marble evaluation on iconic motifs!
"""

from __future__ import annotations

import argparse
import math
import os
import time
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from marblesynth.fast_polish import get_cuda_graph_polisher
from marblesynth.midi_utils import BUILTIN_MELODIES
from marblesynth.musical_loops import generate_musical_loop_dataset
from marblesynth.physics import ScoreEvent, verify_contraption_against_score
from marblesynth.shared_bar import extract_pitch_slots, shared_tensors_to_contraption
from marblesynth.shared_model import SharedBarConfig, SharedBarSynth42M
from train_shared import SharedBarDataset, eval_loss


def eval_iconic_1marble(model: SharedBarSynth42M, device: torch.device) -> Dict[str, float]:
    """Zero-cheating 1-marble, 0-bumper evaluation on 4 iconic musical motifs using CUDA-Graph polish."""
    pol = get_cuda_graph_polisher(batch_size=64, u_max=7, k_max=10)
    motifs = [
        BUILTIN_MELODIES["interstellar"]["events"][:8],  # 3 bars, 8 notes (pendulum!)
        BUILTIN_MELODIES["tetris"]["events"][:7],        # 5 bars, 7 notes (mirror run!)
        BUILTIN_MELODIES["fur_elise"]["events"][:9],     # 6 bars, 9 notes (pendulum + run!)
        BUILTIN_MELODIES["bach_c"]["events"][:8],        # 5 bars, 8 notes (cyclic arpeggio!)
    ]
    ex_cnt = 0
    pitches = []
    maes = []
    for evs_raw in motifs:
        t_sh = evs_raw[0].time - 0.35
        evs = [ScoreEvent(round(e.time - t_sh, 4), e.pitch, e.velocity, 0) for e in evs_raw]
        slots, spitches, hls = extract_pitch_slots(evs)
        rel_t = [e.time for e in evs]
        em_r, ub_r = model.generate(rel_t, slots, hls, num_candidates=64, temperature=0.95, device=device)
        em_p, ub_p, losses = pol.polish(em_r, ub_r, torch.tensor(slots), torch.tensor(hls), torch.tensor(rel_t), t_emit=0.0, steps=180)
        top = torch.argsort(losses)[:20].cpu().tolist()
        em_np, ub_np = em_p.cpu().numpy(), ub_p.cpu().numpy()
        best = None
        for i in top:
            c = shared_tensors_to_contraption(em_np[i], ub_np[i], spitches, t_emit=0.0)
            rep = verify_contraption_against_score(c, evs, t_end=evs[-1].time + 0.12)
            if best is None or (rep["exact_match"], rep["pitch_accuracy"], -rep["mae_ms"]) > (
                best["exact_match"], best["pitch_accuracy"], -best["mae_ms"]
            ):
                best = rep
        ex_cnt += int(best["exact_match"])
        pitches.append(best["pitch_accuracy"])
        maes.append(best["mae_ms"])
    return {
        "exact_pct": 100.0 * ex_cnt / len(motifs),
        "pitch_pct": 100.0 * float(np.mean(pitches)),
        "mae_ms": float(np.mean(maes)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_musical", type=int, default=16000)
    parser.add_argument("--n_val", type=int, default=512)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3.2e-4)
    parser.add_argument("--seed", type=int, default=7777)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    os.makedirs("data", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    mus_train_path = f"data/musical_loops_{args.n_musical}.npz"
    mus_val_path = f"data/musical_loops_val_{args.n_val}.npz"
    base_train_path = "data/shared_train_16000.npz"

    if not os.path.exists(mus_train_path):
        print(f"[MusicalLoops] Harvesting {args.n_musical} 1-marble musical-loop machines ({args.workers} workers)...", flush=True)
        t0 = time.perf_counter()
        generate_musical_loop_dataset(mus_train_path, n_samples=args.n_musical, n_workers=args.workers, seed=args.seed)
        print(f"[MusicalLoops] Saved {mus_train_path} in {time.perf_counter()-t0:.1f}s", flush=True)

    if not os.path.exists(mus_val_path):
        print(f"[MusicalLoops] Harvesting {args.n_val} validation musical-loop machines...", flush=True)
        t0 = time.perf_counter()
        generate_musical_loop_dataset(mus_val_path, n_samples=args.n_val, n_workers=max(1, min(4, args.workers)), seed=args.seed + 555555)
        print(f"[MusicalLoops] Saved {mus_val_path} in {time.perf_counter()-t0:.1f}s", flush=True)

    cfg = SharedBarConfig()
    ds_mus = SharedBarDataset(mus_train_path, max_notes=cfg.max_notes, max_bars=cfg.max_bars, augment=True)
    if os.path.exists(base_train_path):
        ds_base = SharedBarDataset(base_train_path, max_notes=cfg.max_notes, max_bars=cfg.max_bars, augment=True)
        train_ds = ConcatDataset([ds_mus, ds_mus, ds_base])  # 2:1 weighting toward musical loops!
        print(f"[Data] Combined 2x MusicalLoops ({len(ds_mus)}) + SharedBase ({len(ds_base)}) = {len(train_ds)} effective samples/epoch", flush=True)
    else:
        train_ds = ds_mus

    val_ds = SharedBarDataset(mus_val_path, max_notes=cfg.max_notes, max_bars=cfg.max_bars, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)

    model = SharedBarSynth42M(cfg).to(device)
    # Warm-start from v1 best checkpoint for faster, cleaner convergence!
    v1_path = "checkpoints/sharedbar_42m_best.pt"
    if os.path.exists(v1_path):
        ck = torch.load(v1_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        print(f"[Model] Warm-started SharedBarSynth-49M v2 from {v1_path}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.08)
    total_steps = args.epochs * len(train_loader)
    warmup = max(25, int(0.08 * total_steps))

    def lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        p = (s - warmup) / max(1, total_steps - warmup)
        return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    best_val = float("inf")
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        tr_l, nb = 0.0, 0
        for nc, ns, nm, bhl, bm, em, br in train_loader:
            nc, ns, nm = nc.to(device, non_blocking=True), ns.to(device, non_blocking=True), nm.to(device, non_blocking=True)
            bhl, bm, em, br = bhl.to(device, non_blocking=True), bm.to(device, non_blocking=True), em.to(device, non_blocking=True), br.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(nc, ns, nm, bhl, bm, em, br)
                loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_l += float(loss.item())
            nb += 1

        vm = eval_loss(model, val_loader, device)
        extra = ""
        if ep in (5, 10, 15, args.epochs):
            im = eval_iconic_1marble(model, device)
            extra = f" | Iconic 1-Marble: Exact={im['exact_pct']:.0f}% Pitch={im['pitch_pct']:.1f}% MAE={im['mae_ms']:.1f}ms"

        print(
            f"Epoch {ep:02d}/{args.epochs} ({time.perf_counter()-t_ep:4.1f}s) | "
            f"train={tr_l/max(1,nb):.4f} val={vm['loss']:.4f} (bar_ce={vm['bar_ce']:.3f}, em_ce={vm['em_ce']:.3f}){extra}",
            flush=True,
        )
        payload = {
            "model_state_dict": model.state_dict(),
            "config": cfg.__dict__,
            "epoch": ep,
            "val_loss": vm["loss"],
            "n_params": model.count_parameters(),
            "version": "v2_musical_loops",
        }
        torch.save(payload, "checkpoints/sharedbar_42m_v2_latest.pt")
        if vm["loss"] < best_val:
            best_val = vm["loss"]
            torch.save(payload, "checkpoints/sharedbar_42m_best.pt")

    print(f"[Done] SharedBarSynth-49M v2 finished in {time.perf_counter()-t_start:.1f}s. Best musical val_loss={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
