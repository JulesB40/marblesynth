"""
Reproducible Held-Out Musical Benchmark Suite for MarbleSynth Paper Evaluation.

30 diverse symbolic scores across 3 length regimes (strictly disjoint from RL training seeds):
  - Short  (10 songs, 15–20 notes): 4 iconic motifs + 6 unseen procedural motifs
  - Medium (10 songs, 42–58 notes): 10 unseen multi-phrase musical pieces
  - Long   (10 songs, 90–149 notes): tetris_full (90n), grand_coaster_60s (149n), + 8 unseen full-length pieces
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from marblesynth.midi_utils import BUILTIN_MELODIES
from marblesynth.physics import ScoreEvent


@dataclass
class BenchmarkSong:
    song_id: str
    bucket: str  # "short" | "medium" | "long"
    events: List[ScoreEvent]
    n_unique: int
    duration_sec: float


SCALES = [
    [60, 62, 64, 65, 67, 69, 71, 72],       # C major
    [57, 59, 60, 62, 64, 65, 67, 69, 72],   # A minor
    [62, 64, 65, 67, 69, 70, 72, 74],       # D minor
    [60, 63, 65, 67, 70, 72, 75],           # C minor pentatonic
    [55, 57, 59, 60, 62, 64, 66, 67, 71],   # G major
    [52, 55, 57, 59, 60, 62, 64, 67, 69, 71],  # E minor wide
]


def _generate_musical_piece(rng: np.random.Generator, target_notes: int, style: int) -> List[ScoreEvent]:
    """Generates a realistic structured melody with motifs, phrasing, repeated notes, and scale runs."""
    scale = SCALES[style % len(SCALES)]
    # Pick a realistic active pitch palette (5..12 pitches depending on length)
    if target_notes <= 24:
        k_pal = int(rng.integers(5, min(8, len(scale)) + 1))
    elif target_notes <= 65:
        k_pal = int(rng.integers(6, min(10, len(scale)) + 1))
    else:
        lo_p = min(7, len(scale))
        k_pal = int(rng.integers(lo_p, len(scale) + 1))
    pal = sorted(rng.choice(scale, size=k_pal, replace=False).tolist())

    # Build 2-3 reusable 4..6-note motifs (just like real classical & arcade melodies!)
    n_motifs = 2 if target_notes <= 24 else 3
    motifs: List[List[int]] = []
    for m_i in range(n_motifs):
        mlen = int(rng.integers(4, 7))
        m_pitches = []
        idx = int(rng.integers(0, len(pal)))
        for j in range(mlen):
            if j > 0 and rng.random() < 0.16:
                pass  # back-to-back repeated note (A -> A)
            elif j >= 2 and rng.random() < 0.30:
                idx = pal.index(m_pitches[-2])  # ABA alternation
            else:
                step = int(rng.choice([-2, -1, -1, 1, 1, 2]))
                idx = max(0, min(len(pal) - 1, idx + step))
            m_pitches.append(pal[idx])
        motifs.append(m_pitches)

    bpm = float(rng.uniform(104.0, 148.0))
    beat = 60.0 / bpm
    # Rhythmic cell (eighth, quarter, dotted-eighth)
    rhy_cells = [
        [0.5, 0.5, 1.0, 0.5, 0.5, 1.0],
        [0.5, 0.5, 0.5, 0.5, 1.0, 1.0],
        [0.75, 0.5, 0.75, 1.0],
        [0.5, 1.0, 0.5, 0.5, 0.5, 1.0],
    ]
    rhy = rhy_cells[style % len(rhy_cells)]

    events: List[ScoreEvent] = []
    t = 0.50
    step_i = 0
    phrase_len = 8 if target_notes <= 24 else 12
    while len(events) < target_notes:
        # Pick motif (with occasional variation/transposition)
        m = motifs[(step_i // max(1, len(motifs[0]))) % len(motifs)]
        if rng.random() < 0.25:
            m = list(reversed(m))
        for p in m:
            if len(events) >= target_notes:
                break
            events.append(ScoreEvent(time=round(t, 4), pitch=int(p), velocity=0.8, voice=0))
            dt = beat * rhy[step_i % len(rhy)]
            # Add musical phrase breath at phrase boundaries
            if (len(events) % phrase_len == 0) and (len(events) < target_notes):
                dt += beat * float(rng.choice([0.5, 1.0]))
            t += max(0.18, min(1.15, dt))
            step_i += 1
    return events


def build_paper_benchmark() -> List[BenchmarkSong]:
    """Returns the fixed 30-song paper evaluation suite (10 Short, 10 Medium, 10 Long)."""
    songs: List[BenchmarkSong] = []

    def _add(sid: str, bucket: str, evs: List[ScoreEvent]) -> None:
        ordered = sorted(evs, key=lambda e: e.time)
        uniq = len(set(e.pitch for e in ordered if e.pitch > 0))
        dur = round(ordered[-1].time - ordered[0].time, 2) if len(ordered) >= 2 else 0.0
        songs.append(BenchmarkSong(song_id=sid, bucket=bucket, events=ordered, n_unique=uniq, duration_sec=dur))

    # --- 10 SHORT SONGS (15-20 notes) ---
    for mid in ("interstellar", "tetris", "fur_elise", "mario"):
        _add(mid, "short", BUILTIN_MELODIES[mid]["events"])
    for i in range(6):
        rng = np.random.default_rng(9100 + i * 37)
        n_n = int(rng.integers(16, 21))
        _add(f"proc_short_{i+1}", "short", _generate_musical_piece(rng, n_n, style=i))

    # --- 10 MEDIUM SONGS (42-58 notes) ---
    for i in range(10):
        rng = np.random.default_rng(9200 + i * 53)
        n_n = int(rng.integers(44, 57))
        _add(f"proc_med_{i+1}", "medium", _generate_musical_piece(rng, n_n, style=i))

    # --- 10 LONG SONGS (90-149 notes) ---
    _add("tetris_full", "long", BUILTIN_MELODIES["tetris_full"]["events"])
    _add("grand_coaster_60s", "long", BUILTIN_MELODIES["grand_coaster_60s"]["events"])
    for i in range(8):
        rng = np.random.default_rng(9300 + i * 71)
        n_n = int(rng.integers(92, 136))
        _add(f"proc_long_{i+1}", "long", _generate_musical_piece(rng, n_n, style=i))

    return songs


if __name__ == "__main__":
    suite = build_paper_benchmark()
    for b in ("short", "medium", "long"):
        sub = [s for s in suite if s.bucket == b]
        print(
            f"{b:6s}: {len(sub)} songs | notes={min(len(s.events) for s in sub)}..{max(len(s.events) for s in sub)} "
            f"| uniq={min(s.n_unique for s in sub)}..{max(s.n_unique for s in sub)} "
            f"| dur={min(s.duration_sec for s in sub):.1f}..{max(s.duration_sec for s in sub):.1f}s"
        )
