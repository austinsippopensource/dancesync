"""The actual analysis.

Three measurements, each computed per beat window, per run:

1. dancer-vs-group TIMING: cross-correlate each dancer's joint-angle
   velocity against the group mean in a window around each beat.
   Lag > 0 = this dancer executes late relative to the group.

2. dancer-vs-group SHAPE: at each beat, RMS difference between the
   dancer's joint-angle vector and the group mean -> "same move looks
   measurably different" even when timing is fine.

3. dancer-vs-MUSIC hits: a "hit" is a sharp drop in motion energy
   (a pose being struck and held). Compare hit time to nearest beat.

Then the cross-run step Austin described: a deviation only becomes a
FINDING if it recurs at the same musical moment across runs with a
consistent sign. One-off flubs are reported separately at low priority.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import correlate, find_peaks

from .beats import BeatGrid
from .features import ANGLE_NAMES, GRID_HZ, AngleSeries

# thresholds (tunable; exposed via CLI later)
TIMING_FLAG_S = 0.08          # 80 ms — visibly off at typical tempos
SHAPE_FLAG_RAD = 0.35         # ~20 degrees mean joint difference
HIT_FLAG_S = 0.10
MIN_RUNS_FOR_PATTERN = 2      # deviation must appear in >= this many runs
VIS_GATE = 0.5                # ignore windows where tracking quality is poor
WINDOW_BEATS = 2.0            # timing window length, in beats


@dataclass
class Finding:
    kind: str                 # "timing" | "shape" | "music_hit"
    canonical_id: int
    t_center: float           # music time, seconds
    value: float              # mean signed offset (s) or angle diff (rad)
    per_run: dict[int, float]
    n_runs: int
    detail: str = ""

    @property
    def is_pattern(self) -> bool:
        vals = list(self.per_run.values())
        same_sign = all(v > 0 for v in vals) or all(v < 0 for v in vals)
        return self.n_runs >= MIN_RUNS_FOR_PATTERN and same_sign


@dataclass
class AnalysisResult:
    findings: list[Finding] = field(default_factory=list)
    one_offs: list[Finding] = field(default_factory=list)

    def sorted_findings(self) -> list[Finding]:
        return sorted(self.findings, key=lambda f: -abs(f.value))


def _angle_velocity(s: AngleSeries) -> np.ndarray:
    v = np.gradient(s.angles, axis=0)          # (T, 8)
    return v.mean(axis=1)                      # (T,) scalar motion signal


def _window_lag(sig_a: np.ndarray, sig_b: np.ndarray, hz: float, max_lag_s: float = 0.4) -> float | None:
    """Lag of sig_a relative to sig_b (seconds). Positive = a is late."""
    a = sig_a - sig_a.mean()
    b = sig_b - sig_b.mean()
    if np.allclose(a, 0) or np.allclose(b, 0):
        return None
    corr = correlate(a, b, mode="full")
    max_lag = int(max_lag_s * hz)
    mid = len(a) - 1
    lo, hi = mid - max_lag, mid + max_lag + 1
    lag = int(np.argmax(corr[lo:hi])) + lo - mid
    return lag / hz


def _detect_hits(energy: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Times where motion energy drops sharply and stays low (struck poses)."""
    de = -np.gradient(energy)
    thr = de.mean() + 1.5 * de.std()
    peaks, _ = find_peaks(de, height=thr, distance=int(0.25 * GRID_HZ))
    return t[peaks]


def analyze(
    series: list[AngleSeries],   # all dancers x all runs, on common grid
    beat_grid: BeatGrid,
    n_dancers: int,
    n_runs: int,
) -> AnalysisResult:
    result = AnalysisResult()
    hz = GRID_HZ
    beat_period = 60.0 / max(beat_grid.bpm, 1e-6)
    half_win = WINDOW_BEATS * beat_period / 2

    by_run: dict[int, dict[int, AngleSeries]] = {}
    for s in series:
        by_run.setdefault(s.run_index, {})[s.canonical_id] = s

    grid_t = series[0].t

    # ---- 1 & 2: per-beat timing lag and shape difference vs group ----
    for beat_t in beat_grid.beat_times:
        sel = (grid_t >= beat_t - half_win) & (grid_t <= beat_t + half_win)
        if sel.sum() < 4:
            continue
        for d in range(n_dancers):
            lags: dict[int, float] = {}
            shapes: dict[int, float] = {}
            for r in range(n_runs):
                run = by_run.get(r, {})
                me = run.get(d)
                others = [run[o] for o in run if o != d]
                if me is None or not others:
                    continue
                if me.visibility[sel].mean() < VIS_GATE:
                    continue
                group_vel = np.mean([_angle_velocity(o)[sel] for o in others], axis=0)
                lag = _window_lag(_angle_velocity(me)[sel], group_vel, hz)
                if lag is not None:
                    lags[r] = lag
                bi = int(np.argmin(np.abs(grid_t - beat_t)))
                group_ang = np.mean([o.angles[bi] for o in others], axis=0)
                shapes[r] = float(np.sqrt(np.mean((me.angles[bi] - group_ang) ** 2)))

            _collect(result, "timing", d, beat_t, lags, TIMING_FLAG_S)
            _collect_shape(result, d, beat_t, shapes, grid_t, by_run, n_runs)

    # ---- 3: hit timing vs music ----
    for d in range(n_dancers):
        offsets_by_beat: dict[float, dict[int, float]] = {}
        for r in range(n_runs):
            s = by_run.get(r, {}).get(d)
            if s is None:
                continue
            for hit_t in _detect_hits(s.energy, s.t):
                b = beat_grid.nearest_beat(hit_t)
                off = hit_t - b
                if abs(off) < beat_period / 2:
                    offsets_by_beat.setdefault(round(b, 2), {})[r] = float(off)
        for b, per_run in offsets_by_beat.items():
            _collect(result, "music_hit", d, b, per_run, HIT_FLAG_S)

    return result


def _collect(result: AnalysisResult, kind: str, dancer: int, t: float,
             per_run: dict[int, float], threshold: float) -> None:
    flagged = {r: v for r, v in per_run.items() if abs(v) >= threshold}
    if not flagged:
        return
    f = Finding(
        kind=kind, canonical_id=dancer, t_center=t,
        value=float(np.mean(list(flagged.values()))),
        per_run=flagged, n_runs=len(flagged),
    )
    (result.findings if f.is_pattern else result.one_offs).append(f)


def _collect_shape(result: AnalysisResult, dancer: int, beat_t: float,
                   shapes: dict[int, float], grid_t, by_run, n_runs) -> None:
    flagged = {r: v for r, v in shapes.items() if v >= SHAPE_FLAG_RAD}
    if not flagged:
        return
    # which joints differ most (averaged over flagged runs)
    bi = int(np.argmin(np.abs(grid_t - beat_t)))
    diffs = np.zeros(len(ANGLE_NAMES))
    cnt = 0
    for r in flagged:
        run = by_run.get(r, {})
        me = run.get(dancer)
        others = [run[o] for o in run if o != dancer]
        if me is None or not others:
            continue
        group = np.mean([o.angles[bi] for o in others], axis=0)
        diffs += np.abs(me.angles[bi] - group)
        cnt += 1
    worst = ANGLE_NAMES[int(np.argmax(diffs))] if cnt else "?"
    f = Finding(
        kind="shape", canonical_id=dancer, t_center=beat_t,
        value=float(np.mean(list(flagged.values()))),
        per_run=flagged, n_runs=len(flagged),
        detail=f"largest difference at {worst}",
    )
    # shape findings are unsigned; pattern = recurs in enough runs
    if f.n_runs >= MIN_RUNS_FOR_PATTERN:
        result.findings.append(f)
    else:
        result.one_offs.append(f)
