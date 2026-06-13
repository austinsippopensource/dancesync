"""Beat and downbeat grid from the music track (reference run's audio)."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from .audio_sync import SR


@dataclass
class BeatGrid:
    bpm: float
    beat_times: np.ndarray  # seconds, in music time (reference clock)

    def nearest_beat(self, t: float) -> float:
        i = int(np.argmin(np.abs(self.beat_times - t)))
        return float(self.beat_times[i])


def detect_beats(y: np.ndarray, sr: int = SR) -> BeatGrid:
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    return BeatGrid(bpm=bpm, beat_times=np.asarray(beat_times))
