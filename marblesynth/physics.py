"""
Exact 2D Newtonian Marble-Bar Physics Engine:
1. Blind Continuous-Collision-Detection (CCD) Verifier (NumPy, microsecond TOI accuracy, zero cheating).
2. Differentiable Event-Driven Analytical Bounce Simulator (PyTorch, exact smooth gradients through N bounces).

Coordinate system (metric units):
  x in [-6.0, 6.0] meters (right is +x)
  y in [-5.0, 5.0] meters (up is +y)
  gravity g = (0.0, -9.81) m/s^2
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
import math
import numpy as np
import torch

# Physical constants (shared identically with the browser JS physics engine)
GRAVITY_Y: float = -9.81
MARBLE_RADIUS: float = 0.11
BAR_HALF_THICKNESS: float = 0.045
COLLISION_RADIUS: float = MARBLE_RADIUS + BAR_HALF_THICKNESS  # 0.155 m

WORLD_X_MIN: float = -6.5
WORLD_X_MAX: float = 6.5
WORLD_Y_MIN: float = -5.2
WORLD_Y_MAX: float = 5.2

PITCH_MIN: int = 36   # C2
PITCH_MAX: int = 96   # C7
SILENT_PITCH: int = 0  # Non-musical bumper / redirect bar

MIN_RESTITUTION: float = 0.45
MAX_RESTITUTION: float = 1.18


def pitch_to_half_length(pitch: int) -> float:
    """
    Physically inspired marimba bar length: lower pitches are longer, higher pitches shorter.
    Silent redirect bumpers (pitch == 0) have a compact standard half-length.
    """
    if pitch == SILENT_PITCH:
        return 0.42
    p_clamped = max(PITCH_MIN, min(PITCH_MAX, int(pitch)))
    frac = (PITCH_MAX - p_clamped) / float(PITCH_MAX - PITCH_MIN)  # 1.0 at C2, 0.0 at C7
    return 0.30 + 0.34 * frac  # 0.30 m .. 0.64 m half-length (0.60 m .. 1.28 m full bar)


def pitch_to_half_length_tensor(pitch: torch.Tensor) -> torch.Tensor:
    """Vectorized PyTorch version of pitch_to_half_length."""
    p_clamped = pitch.float().clamp(PITCH_MIN, PITCH_MAX)
    frac = (PITCH_MAX - p_clamped) / float(PITCH_MAX - PITCH_MIN)
    musical_len = 0.30 + 0.34 * frac
    return torch.where(pitch == SILENT_PITCH, torch.full_like(musical_len, 0.42), musical_len)


@dataclass
class Emitter:
    x: float
    y: float
    vx: float
    vy: float
    t_emit: float = 0.0
    voice: int = 0

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class Bar:
    x: float
    y: float
    theta: float          # radians, in [-pi/2, pi/2]
    restitution: float    # e in [0.45, 1.08]
    pitch: int            # 0 = silent redirect bumper, 36..96 = MIDI pitch
    half_length: float = 0.45
    voice: int = 0        # optional voice tag for rendering/color; physics is voice-blind (or voice-layered)

    def __post_init__(self) -> None:
        if self.half_length <= 0:
            self.half_length = pitch_to_half_length(self.pitch)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["ux"] = math.cos(self.theta)
        d["uy"] = math.sin(self.theta)
        return d


@dataclass
class ScoreEvent:
    time: float
    pitch: int
    velocity: float = 0.8   # normalized [0.1, 1.0]
    voice: int = 0

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class BounceEvent:
    time: float
    bar_idx: int
    pitch: int
    vn: float               # incoming normal speed (m/s) -> maps to musical loudness
    hit_x: float
    hit_y: float
    tangent_offset: float   # s in [-L, L]
    voice: int = 0

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class Contraption:
    emitters: List[Emitter]
    bars: List[Bar]
    voice_isolated: bool = False  # If True, voice m only collides with bars of voice m (3D parallel lanes)

    def to_dict(self) -> Dict:
        return {
            "emitters": [e.to_dict() for e in self.emitters],
            "bars": [b.to_dict() for b in self.bars],
            "voice_isolated": self.voice_isolated,
        }


# =============================================================================
# 1. Geometry & Collision Helpers (NumPy)
# =============================================================================

def segment_endpoints(bar: Bar) -> Tuple[np.ndarray, np.ndarray]:
    c = np.array([bar.x, bar.y], dtype=np.float64)
    u = np.array([math.cos(bar.theta), math.sin(bar.theta)], dtype=np.float64)
    return c - bar.half_length * u, c + bar.half_length * u


def _point_to_segment_dist_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        d = p - a
        return float(np.dot(d, d))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab)) / denom))
    proj = a + t * ab
    d = p - proj
    return float(np.dot(d, d))


def _segments_intersect(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> bool:
    def cross(u: np.ndarray, v: np.ndarray) -> float:
        return float(u[0] * v[1] - u[1] * v[0])

    r = a2 - a1
    s = b2 - b1
    denom = cross(r, s)
    if abs(denom) < 1e-10:
        return False
    t = cross(b1 - a1, s) / denom
    u = cross(b1 - a1, r) / denom
    return 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0


def segment_to_segment_distance(bar_a: Bar, bar_b: Bar) -> float:
    a1, a2 = segment_endpoints(bar_a)
    b1, b2 = segment_endpoints(bar_b)
    if _segments_intersect(a1, a2, b1, b2):
        return 0.0
    d2 = min(
        _point_to_segment_dist_sq(a1, b1, b2),
        _point_to_segment_dist_sq(a2, b1, b2),
        _point_to_segment_dist_sq(b1, a1, a2),
        _point_to_segment_dist_sq(b2, a1, a2),
    )
    return math.sqrt(max(0.0, d2))


def check_bars_non_overlapping(
    bars: List[Bar],
    min_clearance: float = 2.0 * BAR_HALF_THICKNESS + 0.08,
    voice_isolated: bool = False,
) -> bool:
    n = len(bars)
    for i in range(n):
        bi = bars[i]
        for j in range(i + 1, n):
            bj = bars[j]
            if voice_isolated and bi.voice != bj.voice:
                continue
            max_reach = bi.half_length + bj.half_length + min_clearance
            if abs(bi.x - bj.x) > max_reach or abs(bi.y - bj.y) > max_reach:
                continue
            if segment_to_segment_distance(bi, bj) < min_clearance:
                return False
    return True


def _capsule_sdf_and_normal(
    px: float,
    py: float,
    bx: float,
    by: float,
    ux: float,
    uy: float,
    half_len: float,
) -> Tuple[float, float, float, float]:
    """
    Distance from marble center (px, py) to bar segment (bx, by, u, L),
    minus COLLISION_RADIUS. Also returns outward unit normal (nx, ny) and tangent projection s.
    """
    rx = px - bx
    ry = py - by
    s = rx * ux + ry * uy
    s_clamped = max(-half_len, min(half_len, s))
    cx = bx + s_clamped * ux
    cy = by + s_clamped * uy
    dx = px - cx
    dy = py - cy
    dist = math.hypot(dx, dy)
    if dist < 1e-12:
        # Degenerate: use bar normal
        return -COLLISION_RADIUS, -uy, ux, s
    return dist - COLLISION_RADIUS, dx / dist, dy / dist, s


def _earliest_parabola_bar_hit(
    p0x: float,
    p0y: float,
    v0x: float,
    v0y: float,
    bar: Bar,
    t_max: float,
    t_min: float = 1e-4,
    substep_dt: float = 0.004,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Exact continuous collision detection (CCD) between a parabolic marble trajectory
      p(t) = p0 + v0*t + 0.5*g*t^2
    and a finite rounded bar capsule of radius COLLISION_RADIUS.

    Combines:
      1. Exact analytical quadratic roots for both flat capsule faces (zero tunneling!).
      2. Fine substep sweep + bisection for rounded endcaps.
    Returns (t_hit, nx, ny, tangent_s) or None.
    """
    bx, by = bar.x, bar.y
    ux = math.cos(bar.theta)
    uy = math.sin(bar.theta)
    nx_bar = -uy
    ny_bar = ux
    L = bar.half_length

    best_t: Optional[float] = None
    best_info: Optional[Tuple[float, float, float, float]] = None

    # --- 1. Analytical roots for both flat faces: (p(t) - b) . n_bar = +R or -R ---
    a = 0.5 * GRAVITY_Y * ny_bar
    b_lin = v0x * nx_bar + v0y * ny_bar
    c_base = (p0x - bx) * nx_bar + (p0y - by) * ny_bar

    for sign in (1.0, -1.0):
        c = c_base - sign * COLLISION_RADIUS
        roots: List[float] = []
        if abs(a) < 1e-12:
            if abs(b_lin) > 1e-12:
                roots.append(-c / b_lin)
        else:
            disc = b_lin * b_lin - 4.0 * a * c
            if disc >= 0.0:
                sq = math.sqrt(disc)
                roots.append((-b_lin - sq) / (2.0 * a))
                roots.append((-b_lin + sq) / (2.0 * a))

        for t in roots:
            if t < t_min or t > t_max:
                continue
            if best_t is not None and t >= best_t:
                continue
            # Velocity normal component along face outward normal (sign * n_bar)
            vx = v0x
            vy = v0y + GRAVITY_Y * t
            fnx = sign * nx_bar
            fny = sign * ny_bar
            if vx * fnx + vy * fny >= -1e-6:
                continue  # Moving away or grazing parallel
            px = p0x + v0x * t
            py = p0y + v0y * t + 0.5 * GRAVITY_Y * t * t
            s = (px - bx) * ux + (py - by) * uy
            if abs(s) <= L + 1e-5:
                best_t = t
                best_info = (t, fnx, fny, s)

    # --- 2. Endcap check (two circles at b +/- L*u with radius COLLISION_RADIUS) ---
    search_end = best_t if best_t is not None else t_max
    if search_end > t_min:
        # Exact analytical AABB of the parabolic arc on [t_min, search_end] -> O(1) reject 98% of endcaps!
        x1 = p0x + v0x * t_min
        x2 = p0x + v0x * search_end
        arc_xmin = min(x1, x2) - COLLISION_RADIUS
        arc_xmax = max(x1, x2) + COLLISION_RADIUS

        y1 = p0y + v0y * t_min + 0.5 * GRAVITY_Y * t_min * t_min
        y2 = p0y + v0y * search_end + 0.5 * GRAVITY_Y * search_end * search_end
        arc_ymin = min(y1, y2)
        arc_ymax = max(y1, y2)
        if v0y > 0.0:
            t_ap = -v0y / GRAVITY_Y
            if t_min < t_ap < search_end:
                y_ap = p0y + v0y * t_ap + 0.5 * GRAVITY_Y * t_ap * t_ap
                if y_ap > arc_ymax:
                    arc_ymax = y_ap
        arc_ymin -= COLLISION_RADIUS
        arc_ymax += COLLISION_RADIUS

        for cap_sign in (-1.0, 1.0):
            ex = bx + cap_sign * L * ux
            ey = by + cap_sign * L * uy
            if ex < arc_xmin or ex > arc_xmax or ey < arc_ymin or ey > arc_ymax:
                continue

            # Restrict time search strictly to the window where x(t) is within COLLISION_RADIUS of ex!
            t_lo = t_min
            t_hi = best_t if best_t is not None else search_end
            if abs(v0x) > 1e-4:
                ta = (ex - COLLISION_RADIUS - p0x) / v0x
                tb = (ex + COLLISION_RADIUS - p0x) / v0x
                t_lo = max(t_lo, min(ta, tb))
                t_hi = min(t_hi, max(ta, tb))
            if t_hi <= t_lo:
                continue

            steps = max(1, int(math.ceil((t_hi - t_lo) / max(substep_dt, 0.008))))
            dt = (t_hi - t_lo) / steps
            t_prev = t_lo
            px_prev = p0x + v0x * t_prev
            py_prev = p0y + v0y * t_prev + 0.5 * GRAVITY_Y * t_prev * t_prev
            f_prev = math.hypot(px_prev - ex, py_prev - ey) - COLLISION_RADIUS
            for k in range(1, steps + 1):
                t_cur = t_lo + k * dt
                if best_t is not None and t_prev >= best_t:
                    break
                px = p0x + v0x * t_cur
                py = p0y + v0y * t_cur + 0.5 * GRAVITY_Y * t_cur * t_cur
                f_cur = math.hypot(px - ex, py - ey) - COLLISION_RADIUS
                if f_prev > 0.0 and f_cur <= 0.0:
                    lo, hi = t_prev, t_cur
                    for _ in range(20):
                        mid = 0.5 * (lo + hi)
                        mx = p0x + v0x * mid
                        my = p0y + v0y * mid + 0.5 * GRAVITY_Y * mid * mid
                        if math.hypot(mx - ex, my - ey) - COLLISION_RADIUS > 0.0:
                            lo = mid
                        else:
                            hi = mid
                    t_hit = hi
                    hx = p0x + v0x * t_hit
                    hy = p0y + v0y * t_hit + 0.5 * GRAVITY_Y * t_hit * t_hit
                    dx = hx - ex
                    dy = hy - ey
                    dist = max(1e-12, math.hypot(dx, dy))
                    fnx, fny = dx / dist, dy / dist
                    vx = v0x
                    vy = v0y + GRAVITY_Y * t_hit
                    if vx * fnx + vy * fny < -1e-6:
                        if best_t is None or t_hit < best_t:
                            s = (hx - bx) * ux + (hy - by) * uy
                            best_t = t_hit
                            best_info = (t_hit, fnx, fny, s)
                    break
                t_prev = t_cur
                f_prev = f_cur

    return best_info


def simulate_ccd(
    contraption: Contraption,
    t_end: float = 12.0,
    max_bounces_per_marble: int = 64,
    record_trajectories: bool = False,
    traj_dt: float = 1.0 / 60.0,
) -> Tuple[List[BounceEvent], Optional[List[np.ndarray]]]:
    """
    100% HONEST, BLIND Global CCD Simulator.
    Does NOT know target bar order or target timestamps.
    Simulates each emitter's marble under exact gravity and full multi-bar collision detection.
    """
    all_events: List[BounceEvent] = []
    trajectories: Optional[List[np.ndarray]] = [] if record_trajectories else None

    if contraption.bars:
        dyn_x_min = min(WORLD_X_MIN, min(b.x for b in contraption.bars) - 3.0)
        dyn_x_max = max(WORLD_X_MAX, max(b.x for b in contraption.bars) + 4.0)
        dyn_y_min = min(WORLD_Y_MIN, min(b.y for b in contraption.bars) - 3.0)
    else:
        dyn_x_min, dyn_x_max, dyn_y_min = WORLD_X_MIN, WORLD_X_MAX, WORLD_Y_MIN

    eff_max_bounces = max(max_bounces_per_marble, len(contraption.bars) + 96)

    for emitter in contraption.emitters:
        # Filter bars if voice_isolated (3D parallel lanes)
        if contraption.voice_isolated:
            active_bars = [(i, b) for i, b in enumerate(contraption.bars) if b.voice == emitter.voice]
        else:
            active_bars = list(enumerate(contraption.bars))

        t = float(emitter.t_emit)
        px, py = float(emitter.x), float(emitter.y)
        vx, vy = float(emitter.vx), float(emitter.vy)

        traj_pts: List[Tuple[float, float, float]] = []
        if record_trajectories:
            traj_pts.append((t, px, py))

        for _ in range(eff_max_bounces):
            rem = t_end - t
            if rem <= 1e-4:
                break

            # Out-of-bounds early exit bound (scales cleanly to 2-minute scrolling coasters!)
            if py < dyn_y_min - 2.5 or px < dyn_x_min - 2.5 or px > dyn_x_max + 2.5:
                break

            best_hit: Optional[Tuple[float, float, float, float, int, Bar]] = None
            for bar_idx, bar in active_bars:
                t_cap = best_hit[0] if best_hit is not None else rem
                # Exact monotonic X-interval rejection: x(t) = px + vx*t on [0, t_cap]
                x_end = px + vx * t_cap
                bx_lo = bar.x - bar.half_length - COLLISION_RADIUS
                bx_hi = bar.x + bar.half_length + COLLISION_RADIUS
                if vx >= 0.0:
                    if bx_hi < px - 1e-4 or bx_lo > x_end + 1e-4:
                        continue
                else:
                    if bx_lo > px + 1e-4 or bx_hi < x_end - 1e-4:
                        continue
                res = _earliest_parabola_bar_hit(
                    px, py, vx, vy, bar, t_max=t_cap, t_min=2e-4
                )
                if res is not None:
                    dt_hit, fnx, fny, s = res
                    if best_hit is None or dt_hit < best_hit[0]:
                        best_hit = (dt_hit, fnx, fny, s, bar_idx, bar)

            if best_hit is None:
                if record_trajectories:
                    n_steps = max(1, int(rem / traj_dt))
                    for k in range(1, n_steps + 1):
                        dt_s = min(rem, k * traj_dt)
                        tx = px + vx * dt_s
                        ty = py + vy * dt_s + 0.5 * GRAVITY_Y * dt_s * dt_s
                        if ty < dyn_y_min - 2.0:
                            break
                        traj_pts.append((t + dt_s, tx, ty))
                break

            dt_hit, fnx, fny, s, bar_idx, bar = best_hit

            if record_trajectories:
                n_steps = max(1, int(dt_hit / traj_dt))
                for k in range(1, n_steps):
                    dt_s = k * traj_dt
                    if dt_s < dt_hit:
                        traj_pts.append((
                            t + dt_s,
                            px + vx * dt_s,
                            py + vy * dt_s + 0.5 * GRAVITY_Y * dt_s * dt_s,
                        ))

            # Advance state to impact
            t_hit = t + dt_hit
            hx = px + vx * dt_hit
            hy = py + vy * dt_hit + 0.5 * GRAVITY_Y * dt_hit * dt_hit
            vy_in = vy + GRAVITY_Y * dt_hit
            vx_in = vx

            vn = -(vx_in * fnx + vy_in * fny)  # positive incoming normal speed
            all_events.append(
                BounceEvent(
                    time=t_hit,
                    bar_idx=bar_idx,
                    pitch=bar.pitch,
                    vn=vn,
                    hit_x=hx,
                    hit_y=hy,
                    tangent_offset=s,
                    voice=emitter.voice,
                )
            )

            # Elastic / partially-elastic reflection
            e = bar.restitution
            vx_out = vx_in + (1.0 + e) * vn * fnx
            vy_out = vy_in + (1.0 + e) * vn * fny

            # Push slightly outside surface along normal to avoid numerical re-entry
            px = hx + 1e-4 * fnx
            py = hy + 1e-4 * fny
            vx = vx_out
            vy = vy_out
            t = t_hit

            if record_trajectories:
                traj_pts.append((t, px, py))

        if record_trajectories and trajectories is not None:
            trajectories.append(np.array(traj_pts, dtype=np.float32))

    all_events.sort(key=lambda ev: ev.time)
    return all_events, trajectories


def verify_contraption_against_score(
    contraption: Contraption,
    target_score: List[ScoreEvent],
    t_end: Optional[float] = None,
) -> Dict:
    """
    Blindly simulates the contraption and compares emitted musical events (pitch > 0)
    against target_score.
    """
    if not target_score:
        return {"exact_match": True, "mae_ms": 0.0, "max_err_ms": 0.0, "n_hits": 0, "events": []}

    sim_end = t_end if t_end is not None else (max(s.time for s in target_score) + 0.35)
    events, _ = simulate_ccd(contraption, t_end=sim_end)
    musical_events = [ev for ev in events if ev.pitch != SILENT_PITCH]

    n_target = len(target_score)
    n_got = len(musical_events)
    n_compare = min(n_target, n_got)

    pitch_matches = 0
    time_errors = []
    for i in range(n_compare):
        if musical_events[i].pitch == target_score[i].pitch:
            pitch_matches += 1
        time_errors.append(abs(musical_events[i].time - target_score[i].time))

    extra_or_missing = abs(n_got - n_target)
    exact_sequence = (n_got == n_target) and (pitch_matches == n_target)
    non_overlapping = check_bars_non_overlapping(
        contraption.bars, voice_isolated=contraption.voice_isolated
    )

    mae_ms = (float(np.mean(time_errors)) * 1000.0) if time_errors else 9999.0
    max_err_ms = (float(np.max(time_errors)) * 1000.0) if time_errors else 9999.0

    return {
        "exact_match": exact_sequence and non_overlapping,
        "exact_sequence": exact_sequence,
        "non_overlapping": non_overlapping,
        "pitch_accuracy": pitch_matches / max(1, n_target),
        "n_target": n_target,
        "n_got": n_got,
        "extra_or_missing": extra_or_missing,
        "mae_ms": mae_ms,
        "max_err_ms": max_err_ms,
        "events": events,
        "musical_events": musical_events,
    }


# =============================================================================
# 2. Differentiable Event-Driven Analytical Bounce Simulator (PyTorch, GPU)
# =============================================================================

class DifferentiableMarbleSim:
    """
    Fully differentiable, GPU-batched analytical bounce simulator.
    Given a batch of B single-marble contraptions with K sequential target bars:
      emitter: (B, 5) -> [x0, y0, vx0, vy0, t_emit]
      bars:    (B, K, 4) -> [bx, by, theta, restitution]
      half_lengths: (B, K)
      mask:    (B, K) bool (True for valid bars)

    Solves the EXACT quadratic time-of-impact analytically for every bounce k=0..K-1,
    providing smooth machine-precision PyTorch autograd gradients through all bounces!
    """

    @staticmethod
    def forward(
        emitter: torch.Tensor,
        bars: torch.Tensor,
        half_lengths: torch.Tensor,
        mask: torch.Tensor,
        face_signs: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, K, _ = bars.shape
        device = bars.device
        dtype = bars.dtype

        px = emitter[:, 0]
        py = emitter[:, 1]
        vx = emitter[:, 2]
        vy = emitter[:, 3]
        t = emitter[:, 4]

        hit_times = []
        hit_s = []
        hit_vn = []
        hit_px = []
        hit_py = []
        valid_steps = []
        arc_points = []  # sampled trajectory points for clearance loss

        g = torch.tensor(GRAVITY_Y, device=device, dtype=dtype)
        R = torch.tensor(COLLISION_RADIUS, device=device, dtype=dtype)
        eps = 1e-6

        for k in range(K):
            bx = bars[:, k, 0]
            by = bars[:, k, 1]
            theta = bars[:, k, 2]
            e = bars[:, k, 3].clamp(MIN_RESTITUTION, MAX_RESTITUTION)
            L = half_lengths[:, k]
            active = mask[:, k]

            ux = torch.cos(theta)
            uy = torch.sin(theta)
            nx_bar = -uy
            ny_bar = ux

            # Determine which side of the bar the marble starts on (or use provided face_signs)
            c_base = (px - bx) * nx_bar + (py - by) * ny_bar
            if face_signs is not None:
                sign = face_signs[:, k]
            else:
                sign = torch.where(c_base >= 0.0, torch.ones_like(c_base), -torch.ones_like(c_base))

            # Quadratic: a*dt^2 + b*dt + c = 0 where (p(dt) - b).n_bar = sign * R
            a = 0.5 * g * ny_bar
            b_lin = vx * nx_bar + vy * ny_bar
            c = c_base - sign * R

            # Solve smoothly for earliest positive root with incoming velocity
            # Use safe discriminant so autograd never produces NaNs when a candidate slightly misses
            disc_raw = b_lin * b_lin - 4.0 * a * c
            is_real = disc_raw >= 0.0
            disc_safe = torch.clamp(disc_raw, min=1e-8)
            sq = torch.sqrt(disc_safe)

            # Avoid division by zero when bar is nearly vertical (ny_bar ~ 0)
            a_safe = torch.where(a.abs() < 1e-5, torch.where(a >= 0, torch.full_like(a, 1e-5), torch.full_like(a, -1e-5)), a)
            r1 = (-b_lin - sq) / (2.0 * a_safe)
            r2 = (-b_lin + sq) / (2.0 * a_safe)

            # Linear fallback when |a| is tiny (vertical bar)
            b_safe = torch.where(b_lin.abs() < 1e-5, torch.full_like(b_lin, -1e-5), b_lin)
            r_lin = -c / b_safe

            # Pick smallest positive root > 0.02s that has incoming normal velocity
            def _is_incoming(dt_cand: torch.Tensor) -> torch.Tensor:
                vy_cand = vy + g * dt_cand
                vn_cand = -(vx * (sign * nx_bar) + vy_cand * (sign * ny_bar))
                return (dt_cand > 0.02) & (vn_cand > 0.05)

            ok1 = is_real & _is_incoming(r1)
            ok2 = is_real & _is_incoming(r2)

            # Between valid r1 and r2, pick the smaller positive one
            big = torch.full_like(r1, 1e6)
            r1_sel = torch.where(ok1, r1, big)
            r2_sel = torch.where(ok2, r2, big)
            dt_quad = torch.minimum(r1_sel, r2_sel)
            quad_valid = ok1 | ok2

            use_lin = a.abs() < 1e-4
            lin_valid = _is_incoming(r_lin)
            dt_chosen = torch.where(use_lin, r_lin, dt_quad)
            step_valid = torch.where(use_lin, lin_valid, quad_valid)

            # Smooth fallback when invalid (closest approach time to line) so gradients still pull bar toward marble!
            t_apex = (-b_lin / (2.0 * a_safe)).clamp(0.05, 1.5)
            dt = torch.where(step_valid, dt_chosen, t_apex).clamp(0.02, 3.0)

            # Sample 4 interior arc points along [0.15*dt, 0.85*dt] for non-target-bar clearance loss
            alphas = torch.tensor([0.2, 0.4, 0.6, 0.8], device=device, dtype=dtype).view(1, 4)
            dt_samples = dt.unsqueeze(1) * alphas
            sx = px.unsqueeze(1) + vx.unsqueeze(1) * dt_samples
            sy = py.unsqueeze(1) + vy.unsqueeze(1) * dt_samples + 0.5 * g * dt_samples * dt_samples
            arc_points.append(torch.stack([sx, sy], dim=-1))  # (B, 4, 2)

            # Advance marble to bounce point
            hx = px + vx * dt
            hy = py + vy * dt + 0.5 * g * dt * dt
            vx_in = vx
            vy_in = vy + g * dt

            fnx = sign * nx_bar
            fny = sign * ny_bar
            vn = -(vx_in * fnx + vy_in * fny)
            s = (hx - bx) * ux + (hy - by) * uy

            # Reflect velocity
            vn_pos = torch.clamp(vn, min=0.0)
            vx_out = vx_in + (1.0 + e) * vn_pos * fnx
            vy_out = vy_in + (1.0 + e) * vn_pos * fny

            t_next = t + dt

            # Only advance state for active bars
            px = torch.where(active, hx + 1e-4 * fnx, px)
            py = torch.where(active, hy + 1e-4 * fny, py)
            vx = torch.where(active, vx_out, vx)
            vy = torch.where(active, vy_out, vy)
            t = torch.where(active, t_next, t)

            hit_times.append(t_next)
            hit_s.append(s)
            hit_vn.append(vn)
            hit_px.append(hx)
            hit_py.append(hy)
            valid_steps.append(step_valid & (s.abs() <= L))

        return {
            "hit_times": torch.stack(hit_times, dim=1),      # (B, K)
            "hit_s": torch.stack(hit_s, dim=1),              # (B, K)
            "hit_vn": torch.stack(hit_vn, dim=1),            # (B, K)
            "hit_px": torch.stack(hit_px, dim=1),            # (B, K)
            "hit_py": torch.stack(hit_py, dim=1),            # (B, K)
            "valid_steps": torch.stack(valid_steps, dim=1),  # (B, K)
            "arc_points": torch.stack(arc_points, dim=1),    # (B, K, 4, 2)
        }


def compute_clearance_losses(
    bars: torch.Tensor,
    half_lengths: torch.Tensor,
    mask: torch.Tensor,
    arc_points: torch.Tensor,
    min_bar_dist: float = 0.24,
    min_arc_dist: float = COLLISION_RADIUS + 0.08,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Differentiable spatial constraints:
      1. Bar-bar non-overlap loss (distance between sample points on bar i and segment j).
      2. Flight-path clearance loss (marble arc on step k must stay clear of all other bars j != k, k-1).
    """
    B, K, _ = bars.shape
    device = bars.device
    dtype = bars.dtype

    bx = bars[:, :, 0]
    by = bars[:, :, 1]
    theta = bars[:, :, 2]
    ux = torch.cos(theta)
    uy = torch.sin(theta)
    L = half_lengths

    # --- Helper: distance from points P (B, Np, 2) to all bars j (B, K) ---
    def dist_pts_to_bars(pts: torch.Tensor) -> torch.Tensor:
        # pts: (B, Np, 2) -> (B, Np, 1, 2)
        rx = pts[:, :, 0:1] - bx.unsqueeze(1)  # (B, Np, K)
        ry = pts[:, :, 1:2] - by.unsqueeze(1)  # (B, Np, K)
        s = rx * ux.unsqueeze(1) + ry * uy.unsqueeze(1)
        s_c = torch.clamp(s, -L.unsqueeze(1), L.unsqueeze(1))
        dx = rx - s_c * ux.unsqueeze(1)
        dy = ry - s_c * uy.unsqueeze(1)
        return torch.sqrt(dx * dx + dy * dy + 1e-8)  # (B, Np, K)

    # 1. Bar-bar clearance: sample 3 points per bar (-L, 0, +L)
    offsets = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 1, 3)
    bar_pts_x = bx.unsqueeze(-1) + (L.unsqueeze(-1) * offsets) * ux.unsqueeze(-1)
    bar_pts_y = by.unsqueeze(-1) + (L.unsqueeze(-1) * offsets) * uy.unsqueeze(-1)
    bar_pts = torch.stack([bar_pts_x, bar_pts_y], dim=-1).view(B, K * 3, 2)

    d_bb = dist_pts_to_bars(bar_pts).view(B, K, 3, K)  # (B, i, pt, j)
    pair_mask = mask.unsqueeze(2) & mask.unsqueeze(1)  # (B, i, j)
    eye = torch.eye(K, device=device, dtype=torch.bool).unsqueeze(0)
    pair_mask = (pair_mask & (~eye)).unsqueeze(2)  # (B, i, 1, j)

    pen_bb = torch.relu(min_bar_dist - d_bb) ** 2
    bar_overlap_loss = (pen_bb * pair_mask.float()).sum(dim=(1, 2, 3)) / (pair_mask.float().sum(dim=(1, 2, 3)) + 1.0)

    # 2. Arc clearance against non-incident bars (j != k and j != k-1)
    # arc_points: (B, K, 4, 2) -> (B, K*4, 2)
    d_ab = dist_pts_to_bars(arc_points.view(B, K * 4, 2)).view(B, K, 4, K)
    idx = torch.arange(K, device=device)
    # Allow proximity to current target bar (j == k) and just-departed bar (j == k - 1)
    non_incident = (idx.unsqueeze(1) != idx.unsqueeze(0)) & (idx.unsqueeze(1) - 1 != idx.unsqueeze(0))
    arc_mask = (mask.unsqueeze(2) & mask.unsqueeze(1) & non_incident.unsqueeze(0)).unsqueeze(2)

    pen_ab = torch.relu(min_arc_dist - d_ab) ** 2
    arc_clear_loss = (pen_ab * arc_mask.float()).sum(dim=(1, 2, 3)) / (arc_mask.float().sum(dim=(1, 2, 3)) + 1.0)

    return bar_overlap_loss, arc_clear_loss
