"""
Built-in iconic melodies + real `.mid` MIDI file parser for MarbleSynth-60M.
Supports splitting polyphonic or long scores cleanly into 1..4 synchronized marble voices.
"""

from __future__ import annotations

import io
from typing import Dict, List, Tuple

import mido

from .physics import PITCH_MAX, PITCH_MIN, ScoreEvent


def _build_melody(pairs: List[Tuple[int, float]], bpm: float = 120.0, start_offset: float = 0.35) -> List[ScoreEvent]:
    """Helper: list of (midi_pitch, duration_in_beats) -> ScoreEvents (pitch=0 is a rest)."""
    beat_sec = 60.0 / bpm
    t = start_offset
    events: List[ScoreEvent] = []
    for pitch, beats in pairs:
        if pitch > 0:
            p = max(PITCH_MIN, min(PITCH_MAX, pitch))
            events.append(ScoreEvent(time=round(t, 4), pitch=p, velocity=0.82, voice=0))
        t += beats * beat_sec
    return events


# Iconic melodies tuned to shine as real-physics marble cascades (12-20 notes each)
BUILTIN_MELODIES: Dict[str, Dict] = {
    "tetris": {
        "title": "Tetris Theme (Korobeiniki)",
        "bpm": 144,
        "events": _build_melody([
            (76, 1.0), (71, 0.5), (72, 0.5), (74, 1.0), (72, 0.5), (71, 0.5),
            (69, 1.0), (69, 0.5), (72, 0.5), (76, 1.0), (74, 0.5), (72, 0.5),
            (71, 1.5), (72, 0.5), (74, 1.0), (76, 1.0),
            (72, 1.0), (69, 1.0), (69, 1.0),
        ], bpm=144),
    },
    "fur_elise": {
        "title": "Beethoven — Für Elise",
        "bpm": 128,
        "events": _build_melody([
            (76, 0.5), (75, 0.5), (76, 0.5), (75, 0.5), (76, 0.5), (71, 0.5), (74, 0.5), (72, 0.5),
            (69, 1.5), (60, 0.5), (64, 0.5), (69, 0.5),
            (71, 1.5), (64, 0.5), (68, 0.5), (71, 0.5), (72, 1.0),
        ], bpm=128),
    },
    "mario": {
        "title": "Super Mario Bros. Overworld",
        "bpm": 170,
        "events": _build_melody([
            (76, 0.5), (76, 1.0), (76, 1.0), (72, 0.5), (76, 1.0), (79, 2.0), (67, 2.0),
            (72, 1.5), (67, 1.5), (64, 1.5), (69, 1.0), (71, 1.0), (70, 0.5), (69, 1.0),
            (67, 0.7), (76, 0.7), (79, 0.7), (81, 1.0),
        ], bpm=170),
    },
    "megalovania": {
        "title": "Undertale — Megalovania",
        "bpm": 120,
        "events": _build_melody([
            (62, 0.25), (62, 0.25), (74, 0.5), (69, 0.75), (68, 0.5), (67, 0.5), (65, 0.5), (62, 0.25), (65, 0.25), (67, 0.25),
            (60, 0.25), (60, 0.25), (74, 0.5), (69, 0.75), (68, 0.5), (67, 0.5), (65, 0.5), (62, 0.25), (65, 0.25), (67, 0.25),
        ], bpm=120),
    },
    "bach_c": {
        "title": "Bach — Prelude in C Major (BWV 846)",
        "bpm": 112,
        "events": _build_melody([
            (60, 0.5), (64, 0.5), (67, 0.5), (72, 0.5), (76, 0.5), (67, 0.5), (72, 0.5), (76, 0.5),
            (60, 0.5), (62, 0.5), (69, 0.5), (74, 0.5), (77, 0.5), (69, 0.5), (74, 0.5), (77, 0.5),
            (59, 0.5), (62, 0.5), (67, 0.5), (74, 0.5),
        ], bpm=112),
    },
    "interstellar": {
        "title": "Interstellar — Cornfield Chase Motif",
        "bpm": 108,
        "events": _build_melody([
            (69, 0.5), (76, 0.5), (69, 0.5), (76, 0.5), (69, 0.5), (76, 0.5),
            (71, 0.5), (76, 0.5), (71, 0.5), (76, 0.5), (71, 0.5), (76, 0.5),
            (72, 0.5), (76, 0.5), (72, 0.5), (76, 0.5), (74, 0.5), (76, 0.5), (72, 1.0),
        ], bpm=108),
    },
    "twinkle": {
        "title": "Twinkle Twinkle Little Star",
        "bpm": 120,
        "events": _build_melody([
            (60, 1.0), (60, 1.0), (67, 1.0), (67, 1.0), (69, 1.0), (69, 1.0), (67, 2.0),
            (65, 1.0), (65, 1.0), (64, 1.0), (64, 1.0), (62, 1.0), (62, 1.0), (60, 2.0),
        ], bpm=120),
    },
    "ode_to_joy": {
        "title": "Beethoven — Ode to Joy",
        "bpm": 130,
        "events": _build_melody([
            (64, 1.0), (64, 1.0), (65, 1.0), (67, 1.0), (67, 1.0), (65, 1.0), (64, 1.0), (62, 1.0),
            (60, 1.0), (60, 1.0), (62, 1.0), (64, 1.0), (64, 1.5), (62, 0.5), (62, 2.0),
        ], bpm=130),
    },
    "tetris_full": {
        "title": "Tetris Full Coaster (38s)",
        "bpm": 144,
        "events": _build_melody((
            # Section A
            [
                (76, 1.0), (71, 0.5), (72, 0.5), (74, 1.0), (72, 0.5), (71, 0.5),
                (69, 1.0), (69, 0.5), (72, 0.5), (76, 1.0), (74, 0.5), (72, 0.5),
                (71, 1.5), (72, 0.5), (74, 1.0), (76, 1.0),
                (72, 1.0), (69, 1.0), (69, 1.5), (0, 0.5),
                # Section B
                (74, 1.5), (77, 0.5), (81, 1.0), (79, 0.5), (77, 0.5),
                (76, 1.5), (72, 0.5), (76, 1.0), (74, 0.5), (72, 0.5),
                (71, 1.0), (71, 0.5), (72, 0.5), (74, 1.0), (76, 1.0),
                (72, 1.0), (69, 1.0), (69, 1.5), (0, 0.5),
            ] * 2
            + [
                # Section C (soft bridge)
                (76, 2.0), (72, 2.0), (74, 2.0), (71, 2.0),
                (72, 2.0), (69, 2.0), (68, 2.0), (71, 2.0),
                (76, 2.0), (72, 2.0), (74, 2.0), (71, 2.0),
                (72, 1.0), (76, 1.0), (81, 2.0), (80, 3.0),
            ]
        ), bpm=144),
    },
    "grand_coaster_60s": {
        "title": "Grand Arcade & Classical Coaster (60s)",
        "bpm": 130,
        "events": _build_melody((
            # Tetris A+B
            [
                (76, 1.0), (71, 0.5), (72, 0.5), (74, 1.0), (72, 0.5), (71, 0.5),
                (69, 1.0), (69, 0.5), (72, 0.5), (76, 1.0), (74, 0.5), (72, 0.5),
                (71, 1.5), (72, 0.5), (74, 1.0), (76, 1.0), (72, 1.0), (69, 1.0), (69, 1.5), (0, 0.5),
                (74, 1.5), (77, 0.5), (81, 1.0), (79, 0.5), (77, 0.5),
                (76, 1.5), (72, 0.5), (76, 1.0), (74, 0.5), (72, 0.5),
                (71, 1.0), (71, 0.5), (72, 0.5), (74, 1.0), (76, 1.0), (72, 1.0), (69, 1.0), (69, 1.5), (0, 1.0),
            ]
            # Interstellar Cornfield Chase
            + [
                (69, 0.5), (76, 0.5), (69, 0.5), (76, 0.5), (69, 0.5), (76, 0.5),
                (71, 0.5), (76, 0.5), (71, 0.5), (76, 0.5), (71, 0.5), (76, 0.5),
                (72, 0.5), (76, 0.5), (72, 0.5), (76, 0.5), (74, 0.5), (76, 0.5), (72, 1.5), (0, 1.0),
            ]
            # Fur Elise
            + [
                (76, 0.5), (75, 0.5), (76, 0.5), (75, 0.5), (76, 0.5), (71, 0.5), (74, 0.5), (72, 0.5),
                (69, 1.5), (60, 0.5), (64, 0.5), (69, 0.5),
                (71, 1.5), (64, 0.5), (68, 0.5), (71, 0.5), (72, 1.5), (0, 0.5),
                (76, 0.5), (75, 0.5), (76, 0.5), (75, 0.5), (76, 0.5), (71, 0.5), (74, 0.5), (72, 0.5),
                (69, 1.5), (60, 0.5), (64, 0.5), (69, 0.5),
                (71, 1.5), (64, 0.5), (72, 0.5), (71, 0.5), (69, 2.0), (0, 1.0),
            ]
            # Bach Prelude in C
            + [
                (60, 0.5), (64, 0.5), (67, 0.5), (72, 0.5), (76, 0.5), (67, 0.5), (72, 0.5), (76, 0.5),
                (60, 0.5), (62, 0.5), (69, 0.5), (74, 0.5), (77, 0.5), (69, 0.5), (74, 0.5), (77, 0.5),
                (59, 0.5), (62, 0.5), (67, 0.5), (74, 0.5), (77, 0.5), (67, 0.5), (74, 0.5), (77, 0.5),
                (60, 0.5), (64, 0.5), (67, 0.5), (72, 0.5), (76, 2.0), (0, 1.0),
            ]
            # Ode to Joy finale
            + [
                (64, 1.0), (64, 1.0), (65, 1.0), (67, 1.0), (67, 1.0), (65, 1.0), (64, 1.0), (62, 1.0),
                (60, 1.0), (60, 1.0), (62, 1.0), (64, 1.0), (64, 1.5), (62, 0.5), (62, 2.0),
                (64, 1.0), (64, 1.0), (65, 1.0), (67, 1.0), (67, 1.0), (65, 1.0), (64, 1.0), (62, 1.0),
                (60, 1.0), (60, 1.0), (62, 1.0), (64, 1.0), (62, 1.5), (60, 0.5), (60, 2.0),
            ]
        ), bpm=132),
    },
}


def parse_midi_bytes(
    data: bytes,
    max_notes: int = 480,
    min_ioi: float = 0.11,
    max_duration: float = 120.0,
) -> List[ScoreEvent]:
    """
    Parse an uploaded `.mid` file (30s up to 2 minutes max!) into a clean 1-marble
    melodic ScoreEvent sequence (clamped to C2..C7):
      - Automatically skips MIDI percussion channel (channel 9).
      - Collapses simultaneous chords / dense polyphony by keeping the highest-pitch
        lead melody note in each onset cluster (>= min_ioi apart).
      - Shifts start time so the first note hits at t = 0.45s.
    """
    mid = mido.MidiFile(file=io.BytesIO(data))
    raw_events: List[Tuple[float, int, float]] = []
    cur_t = 0.0
    first_t: float | None = None

    for msg in mid:
        cur_t += float(msg.time)
        if msg.type == "note_on" and msg.velocity > 0:
            if getattr(msg, "channel", 0) == 9:
                continue  # skip drum track
            if first_t is None:
                first_t = cur_t
            if (cur_t - first_t) > max_duration:
                break
            pitch = max(PITCH_MIN, min(PITCH_MAX, int(msg.note)))
            vel = max(0.15, min(1.0, float(msg.velocity) / 127.0))
            raw_events.append((cur_t - first_t, pitch, vel))

    if not raw_events:
        return []

    # Collapse simultaneous chord notes (< 0.085s) by choosing the highest-pitch melody note,
    # then enforce minimum physical 1-marble spacing (min_ioi = 0.11s)
    clusters: List[Tuple[float, int, float]] = []
    for t_rel, pitch, vel in raw_events:
        if clusters and (t_rel - clusters[-1][0]) < 0.085:
            # Prefer higher pitch (top-voice melody) inside a chord
            if pitch > clusters[-1][1]:
                clusters[-1] = (clusters[-1][0], pitch, max(vel, clusters[-1][2]))
        else:
            clusters.append((t_rel, pitch, vel))

    shifted: List[ScoreEvent] = []
    for t_rel, pitch, vel in clusters:
        t_out = round(t_rel + 0.45, 4)
        if shifted and (t_out - shifted[-1].time) < min_ioi:
            continue
        shifted.append(ScoreEvent(time=t_out, pitch=pitch, velocity=vel, voice=0))
        if len(shifted) >= max_notes:
            break

    return shifted


def split_score_into_voices(
    score: List[ScoreEvent],
    max_notes_per_voice: int = 20,
    min_voice_dt: float = 0.11,
    max_voices: int = 4,
) -> List[List[ScoreEvent]]:
    """
    Assigns ScoreEvents into 1..max_voices clean marble streams such that
    within each marble stream:
      - consecutive notes are separated by >= min_voice_dt (physically reachable!)
      - each stream has at most max_notes_per_voice notes (fits model context cleanly!)
    For ordinary 4..20 note monophonic melodies, returns a single stream [score]!
    """
    if not score:
        return []

    sorted_score = sorted(score, key=lambda s: (s.time, s.pitch))
    streams: List[List[ScoreEvent]] = []

    for ev in sorted_score:
        placed = False
        # Prefer the earliest-created stream that can cleanly play this note
        for v_idx, st in enumerate(streams):
            if len(st) < max_notes_per_voice and (ev.time - st[-1].time) >= min_voice_dt:
                st.append(ScoreEvent(time=ev.time, pitch=ev.pitch, velocity=ev.velocity, voice=v_idx))
                placed = True
                break
        if not placed:
            if len(streams) < max_voices:
                v_idx = len(streams)
                streams.append([ScoreEvent(time=ev.time, pitch=ev.pitch, velocity=ev.velocity, voice=v_idx)])
            else:
                # Drop or append only if room; if full, skip notes beyond capacity
                continue

    return streams
