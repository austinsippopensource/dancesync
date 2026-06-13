"""Multi-person pose extraction with MediaPipe Tasks PoseLandmarker.

Output: for each run, a dict of dancer_id -> PoseTrack, where a
PoseTrack is an array of shape (frames, 33, 3) of normalized image
coordinates (x, y, visibility), plus the frame timestamps.

Dancer identity within a run is maintained with a simple centroid
tracker (dance formations move smoothly frame-to-frame, so greedy
nearest-centroid matching works surprisingly well; close-contact
partner work is the known weak spot and will need a re-ID pass later).

Dancer identity ACROSS runs is matched by mean horizontal stage
position — i.e., we assume dancers keep roughly the same spot in the
formation between runs. A manual mapping override is supported in the
CLI for cases where that assumption breaks.

Model file: pose_landmarker_full.task (downloaded on first use, or
pass model_path explicitly). Runs on CPU on both macOS and Windows;
identical code path on both.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
N_LANDMARKS = 33


def ensure_model(model_path: str | Path | None = None) -> Path:
    path = Path(model_path) if model_path else Path.home() / ".dancesync" / "pose_landmarker_full.task"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading pose model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


@dataclass
class PoseTrack:
    dancer_id: int
    timestamps: list[float] = field(default_factory=list)   # seconds, local video time
    landmarks: list[np.ndarray] = field(default_factory=list)  # each (33, 3)

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.timestamps), np.stack(self.landmarks)

    @property
    def mean_x(self) -> float:
        return float(np.mean([lm[:, 0].mean() for lm in self.landmarks]))


class _CentroidTracker:
    """Greedy nearest-centroid identity tracker."""

    def __init__(self, max_jump: float = 0.15):
        self.max_jump = max_jump  # max centroid move (normalized units) between frames
        self.next_id = 0
        self.last_centroids: dict[int, np.ndarray] = {}

    def assign(self, centroids: list[np.ndarray]) -> list[int]:
        ids: list[int] = [-1] * len(centroids)
        unmatched = set(range(len(centroids)))
        # match existing tracks to nearest detection
        for tid, prev in sorted(self.last_centroids.items()):
            best, best_d = None, self.max_jump
            for i in unmatched:
                d = float(np.linalg.norm(centroids[i] - prev))
                if d < best_d:
                    best, best_d = i, d
            if best is not None:
                ids[best] = tid
                unmatched.discard(best)
        for i in unmatched:
            ids[i] = self.next_id
            self.next_id += 1
        self.last_centroids = {ids[i]: centroids[i] for i in range(len(centroids))}
        return ids


def extract_poses(
    video_path: str | Path,
    num_dancers: int,
    model_path: str | Path | None = None,
    stride: int = 1,
) -> dict[int, PoseTrack]:
    """Run pose estimation over a video. `stride` > 1 skips frames for speed."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model = ensure_model(model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=num_dancers,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    tracker = _CentroidTracker()
    tracks: dict[int, PoseTrack] = {}

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % stride:
                frame_idx += 1
                continue
            t = frame_idx / fps
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_img, int(t * 1000))

            persons = []
            for lm_list in result.pose_landmarks:
                arr = np.array([[lm.x, lm.y, lm.visibility] for lm in lm_list])
                persons.append(arr)
            centroids = [p[:, :2].mean(axis=0) for p in persons]
            ids = tracker.assign(centroids)
            for pid, arr in zip(ids, persons):
                tracks.setdefault(pid, PoseTrack(dancer_id=pid))
                tracks[pid].timestamps.append(t)
                tracks[pid].landmarks.append(arr)
            frame_idx += 1
    cap.release()

    # keep the num_dancers longest tracks (drops spurious short detections)
    keep = sorted(tracks.values(), key=lambda tr: -len(tr.timestamps))[:num_dancers]
    return {tr.dancer_id: tr for tr in keep}


def match_dancers_across_runs(runs: list[dict[int, PoseTrack]]) -> list[dict[int, int]]:
    """Map each run's track ids to canonical dancer indices 0..N-1.

    Uses mean horizontal position (stage formation). Returns one
    mapping {track_id -> canonical_id} per run.
    """
    mappings = []
    for run in runs:
        ordered = sorted(run.values(), key=lambda tr: tr.mean_x)
        mappings.append({tr.dancer_id: i for i, tr in enumerate(ordered)})
    return mappings
