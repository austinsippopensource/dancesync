"""Synthetic validation — no videos needed.

1. Audio sync: shift a synthetic music track by a known amount,
   verify offset recovery within 50 ms.
2. Pattern detection: build synthetic dancers where dancer 2 lags
   100 ms in ALL runs (pattern) and dancer 3 flubs once (one-off);
   verify the analyzer separates them correctly.
"""

import numpy as np

from dancesync import audio_sync, compare, features
from dancesync.beats import BeatGrid
from dancesync.features import AngleSeries, GRID_HZ


def test_audio_sync():
    sr = audio_sync.SR
    rng = np.random.default_rng(0)
    dur, bpm = 20.0, 120
    t = np.arange(int(dur * sr)) / sr
    music = 0.05 * rng.standard_normal(len(t))
    for b in np.arange(0, dur, 60 / bpm):       # beats with varying amp + pitch,
        i = int(b * sr)                          # like real music (a pure click
        n = int(0.05 * sr)                       # track would be beat-ambiguous
        amp = rng.uniform(0.3, 1.0)              # under cross-correlation)
        freq = rng.choice([440, 587, 660, 880])
        music[i:i + n] += amp * np.sin(2 * np.pi * freq * t[:n]) * np.exp(-t[:n] * 60)
    true_offset = 1.37
    pad = np.zeros(int(true_offset * sr))
    ref = np.concatenate([pad, music])           # music starts later in ref
    est = audio_sync.offset_seconds(ref, music)
    err = abs(est - true_offset)
    print(f"audio sync: true {true_offset:.3f}s, est {est:.3f}s, err {err*1000:.0f} ms")
    assert err < 0.05, "sync error too large"


def _make_series(canonical_id, run_index, grid, beat_times, lag_s=0.0, flub_at=None):
    """Dancer = smooth choreo signal of joint angles, optionally delayed."""
    base = np.zeros((len(grid), 8))
    for j in range(8):
        base[:, j] = (1.2 + 0.8 * np.sin(2 * np.pi * (grid - lag_s) / 2.0 + j)
                      + 0.3 * np.sin(2 * np.pi * (grid - lag_s) / 0.5 + 2 * j))
    if flub_at is not None:                      # one-run-only late section
        sel = (grid > flub_at) & (grid < flub_at + 1.0)
        shifted_t = grid[sel] - 0.15
        for j in range(8):
            base[sel, j] = (1.2 + 0.8 * np.sin(2 * np.pi * shifted_t / 2.0 + j)
                            + 0.3 * np.sin(2 * np.pi * shifted_t / 0.5 + 2 * j))
    vel = np.gradient(base, axis=0)
    energy = np.abs(vel).mean(axis=1) * GRID_HZ
    return AngleSeries(canonical_id=canonical_id, run_index=run_index, t=grid,
                       angles=base, energy=energy, visibility=np.ones(len(grid)))


def test_pattern_detection():
    grid = features.make_grid(0.0, 16.0)
    beat_times = np.arange(0.5, 15.5, 0.5)       # 120 BPM
    bg = BeatGrid(bpm=120.0, beat_times=beat_times)
    n_dancers, n_runs = 4, 3
    series = []
    for r in range(n_runs):
        for d in range(n_dancers):
            lag = 0.10 if d == 1 else 0.0        # dancer 2 always 100 ms late
            flub = 8.0 if (d == 2 and r == 1) else None  # dancer 3 flubs once
            series.append(_make_series(d, r, grid, beat_times, lag_s=lag, flub_at=flub))

    result = compare.analyze(series, bg, n_dancers, n_runs)
    pat_dancers = {f.canonical_id for f in result.findings if f.kind == "timing"}
    oneoff_dancers = {f.canonical_id for f in result.one_offs if f.kind == "timing"}
    timing_pat = [f for f in result.findings if f.kind == "timing" and f.canonical_id == 1]
    mean_lag = np.mean([f.value for f in timing_pat]) if timing_pat else 0.0

    print(f"pattern findings: {len(result.findings)}, dancers flagged: {sorted(pat_dancers)}")
    print(f"one-offs: {len(result.one_offs)}, dancers: {sorted(oneoff_dancers)}")
    print(f"dancer 2 estimated lag: {mean_lag*1000:.0f} ms (true 100 ms)")

    assert 1 in pat_dancers, "consistent 100ms lag not detected as pattern"
    assert 0 not in pat_dancers and 3 not in pat_dancers, "false positive on clean dancer"
    assert 2 in oneoff_dancers or 2 in pat_dancers, "one-run flub not detected at all"
    assert 0.06 < mean_lag < 0.14, "lag magnitude estimate off"


if __name__ == "__main__":
    test_audio_sync()
    test_pattern_detection()
    print("\nALL TESTS PASSED")
