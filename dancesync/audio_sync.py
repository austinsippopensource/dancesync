"""Align multiple runs of the same routine using the music track.

Each video is filmed separately, so the music starts at a different
wall-clock offset in each file. We extract mono audio with ffmpeg,
compute onset-strength envelopes, and cross-correlate against a
reference run to find each run's offset in seconds.

After alignment, "music time" t=0 is the same musical moment in
every run, which is what makes cross-run pattern detection valid.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import correlate

SR = 22050  # analysis sample rate; plenty for alignment


def extract_audio(video_path: str | Path, sr: int = SR) -> np.ndarray:
    """Extract mono float32 audio from a video file via ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-ac", "1", "-ar", str(sr),
        wav_path,
    ]
    subprocess.run(cmd, check=True)
    y, _ = librosa.load(wav_path, sr=sr, mono=True)
    Path(wav_path).unlink(missing_ok=True)
    return y


HOP = 512
N_MELS = 64


def _mel_features(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Standardized log-mel spectrogram, shape (n_mels, frames).

    Correlating the full spectrogram (per-band, summed) uses the pitch
    SEQUENCE of the music, which gives a unique alignment peak even
    for rhythmically repetitive tracks — where onset envelopes alone
    are ambiguous to within a beat multiple.
    """
    S = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=HOP, n_mels=N_MELS)
    S = librosa.power_to_db(S, ref=np.max)
    S = (S - S.mean(axis=1, keepdims=True)) / (S.std(axis=1, keepdims=True) + 1e-9)
    return S


def offset_seconds(reference: np.ndarray, other: np.ndarray, sr: int = SR) -> float:
    """Seconds to ADD to `other`'s clock to align it with `reference`.

    Positive result means the music starts later in `reference` than
    in `other`.
    """
    ref_S = _mel_features(reference, sr)
    oth_S = _mel_features(other, sr)
    n = max(ref_S.shape[1], oth_S.shape[1])
    ref_S = np.pad(ref_S, ((0, 0), (0, n - ref_S.shape[1])))
    oth_S = np.pad(oth_S, ((0, 0), (0, n - oth_S.shape[1])))
    corr = np.zeros(2 * n - 1)
    for band in range(N_MELS):
        corr += correlate(ref_S[band], oth_S[band], mode="full")
    lag_frames = int(np.argmax(corr)) - (n - 1)
    return lag_frames * HOP / sr


@dataclass
class RunAlignment:
    video: str
    offset_s: float  # add to this run's local time to get music time


def align_runs(video_paths: list[str | Path]) -> list[RunAlignment]:
    """Compute per-run offsets so all runs share a common music clock.

    The first run is the reference (offset 0). For run i, a local
    timestamp t maps to music time t + offset_s.
    """
    audios = [extract_audio(p) for p in video_paths]
    out = [RunAlignment(video=str(video_paths[0]), offset_s=0.0)]
    for path, y in zip(video_paths[1:], audios[1:]):
        out.append(RunAlignment(video=str(path), offset_s=offset_seconds(audios[0], y)))
    return out
