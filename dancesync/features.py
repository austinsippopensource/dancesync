"""Turn raw landmarks into camera- and body-invariant motion features.

Pipeline per dancer per run:
  1. center on mid-hip, scale by torso length  -> position invariance
  2. compute 8 joint angles                    -> body-proportion invariance
  3. resample onto a fixed music-time grid     -> cross-run comparability

The result is an AngleSeries: (T, 8) joint angles in radians on a
common clock, plus a motion-energy signal used for hit detection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# MediaPipe landmark indices
L_SHO, R_SHO = 11, 12
L_ELB, R_ELB = 13, 14
L_WRI, R_WRI = 15, 16
L_HIP, R_HIP = 23, 24
L_KNE, R_KNE = 25, 26
L_ANK, R_ANK = 27, 28

# (name, proximal, joint, distal)
ANGLE_DEFS = [
    ("l_elbow", L_SHO, L_ELB, L_WRI),
    ("r_elbow", R_SHO, R_ELB, R_WRI),
    ("l_shoulder", L_HIP, L_SHO, L_ELB),
    ("r_shoulder", R_HIP, R_SHO, R_ELB),
    ("l_hip", L_SHO, L_HIP, L_KNE),
    ("r_hip", R_SHO, R_HIP, R_KNE),
    ("l_knee", L_HIP, L_KNE, L_ANK),
    ("r_knee", R_HIP, R_KNE, R_ANK),
]
ANGLE_NAMES = [a[0] for a in ANGLE_DEFS]
GRID_HZ = 30.0  # common analysis frame rate


def normalize_pose(lm: np.ndarray) -> np.ndarray:
    """Center on mid-hip and scale by torso length. lm: (33, 3)."""
    xy = lm[:, :2].copy()
    mid_hip = (xy[L_HIP] + xy[R_HIP]) / 2
    mid_sho = (xy[L_SHO] + xy[R_SHO]) / 2
    torso = np.linalg.norm(mid_sho - mid_hip) + 1e-6
    return (xy - mid_hip) / torso


def joint_angles(lm: np.ndarray) -> np.ndarray:
    """8 joint angles (radians) from one frame of landmarks."""
    xy = lm[:, :2]
    out = np.empty(len(ANGLE_DEFS))
    for i, (_, a, b, c) in enumerate(ANGLE_DEFS):
        v1 = xy[a] - xy[b]
        v2 = xy[c] - xy[b]
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        out[i] = np.arccos(np.clip(cosang, -1.0, 1.0))
    return out


@dataclass
class AngleSeries:
    """Per-dancer, per-run motion features on the common music clock."""
    canonical_id: int
    run_index: int
    t: np.ndarray         # music time, seconds (GRID_HZ spacing)
    angles: np.ndarray    # (T, 8) radians
    energy: np.ndarray    # (T,) mean normalized-keypoint speed
    visibility: np.ndarray  # (T,) mean landmark visibility (quality gate)


def build_angle_series(
    timestamps: np.ndarray,
    landmarks: np.ndarray,
    run_offset_s: float,
    canonical_id: int,
    run_index: int,
    grid: np.ndarray,
) -> AngleSeries:
    """Resample one PoseTrack onto the shared music-time grid."""
    music_t = timestamps + run_offset_s
    raw_angles = np.stack([joint_angles(lm) for lm in landmarks])      # (n, 8)
    norm_xy = np.stack([normalize_pose(lm) for lm in landmarks])       # (n, 33, 2)
    vis = landmarks[:, :, 2].mean(axis=1)                              # (n,)

    # motion energy: mean keypoint speed in normalized units
    dt = np.diff(music_t)
    dt[dt <= 0] = 1e-3
    speed = np.linalg.norm(np.diff(norm_xy, axis=0), axis=2).mean(axis=1) / dt
    speed = np.concatenate([[speed[0]], speed])

    def interp(sig: np.ndarray) -> np.ndarray:
        if sig.ndim == 1:
            return np.interp(grid, music_t, sig)
        return np.stack([np.interp(grid, music_t, sig[:, j]) for j in range(sig.shape[1])], axis=1)

    return AngleSeries(
        canonical_id=canonical_id,
        run_index=run_index,
        t=grid,
        angles=interp(raw_angles),
        energy=interp(speed),
        visibility=interp(vis),
    )


def make_grid(t_start: float, t_end: float, hz: float = GRID_HZ) -> np.ndarray:
    n = max(2, int((t_end - t_start) * hz))
    return t_start + np.arange(n) / hz
