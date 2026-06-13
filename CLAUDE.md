# dancesync — CLAUDE.md

## GitHub

- Remote: `https://austinsippopensource@github.com/austinsippopensource/dancesync`
- Account: `austinsippopensource` (OSS account — not the personal one)
- Auth: macOS Keychain (no PAT file; git picks it up automatically)

## What this is

**dancesync** is a CLI tool that analyzes dance routine videos. Film the same routine 2+ times, feed the videos in, and it finds *patterns* — moments where a dancer is consistently early/late vs the group or the music, or holds a measurably different pose shape — then cuts short clips of each problem spot so the team knows exactly what to drill.

Pure Python, CPU-only, cross-platform (macOS/Windows). No GPU required.

---

## Module map

```
dancesync/
  cli.py           Entry point. Orchestrates the 5-stage pipeline.
  audio_sync.py    Align all runs to a shared "music clock" via mel-spectrogram cross-correlation.
  beats.py         Detect beat grid (BPM + beat times) from the reference audio via librosa.
  pose_extract.py  MediaPipe multi-person PoseLandmarker + centroid tracker + cross-run ID matching.
  features.py      Normalize poses (hip-centered, torso-scaled) → 8 joint angles → resample onto music-time grid.
  compare.py       Per-beat analysis: timing lag, pose shape, hit-to-beat offset. Separates patterns from one-offs.
  report.py        Merge findings into focus windows, cut clips with ffmpeg, write report.txt + report.json.
tests/
  test_synthetic.py  No-video validation: audio sync accuracy (<50 ms) and pattern vs one-off detection.
```

---

## Pipeline (5 stages)

1. **Audio sync** (`audio_sync.py`) — extract mono audio with ffmpeg, compute log-mel spectrograms, cross-correlate per-band to find each run's offset in seconds relative to run 1 (the reference). Result: `list[RunAlignment]` with `offset_s` per video.

2. **Beat grid** (`beats.py`) — librosa beat tracking on run 1's audio. Result: `BeatGrid` with `bpm` and `beat_times` array (in music time).

3. **Pose extraction** (`pose_extract.py`) — MediaPipe `PoseLandmarker` in VIDEO mode, per run. `_CentroidTracker` maintains dancer identity within a run frame-to-frame. Cross-run dancer matching is done by sorting tracks by mean horizontal X position (assumes stable formation). Model downloaded automatically to `~/.dancesync/` on first use.

4. **Feature building** (`features.py`) — normalize poses to hip-centered + torso-scaled, compute 8 joint angles (elbow L/R, shoulder L/R, hip L/R, knee L/R), resample onto a 30 Hz music-time grid. Result: `list[AngleSeries]` (one per dancer per run), all sharing the same grid.

5. **Analysis + Report** (`compare.py`, `report.py`) — per beat, per dancer:
   - **Timing**: cross-correlate dancer velocity vs group mean → lag in seconds
   - **Shape**: RMS diff of dancer's joint angles vs group mean at the beat moment
   - **Hits**: detect energy drops (struck poses), compare to nearest beat
   A deviation becomes a **Finding** only if it recurs with the same sign across ≥2 runs. Single-run deviations are `one_offs`. Findings are merged into focus windows, sorted by severity, with clips cut from every run.

---

## Key data structures

| Type | Where | What it holds |
|---|---|---|
| `RunAlignment` | audio_sync | `video` path + `offset_s` (add to local time → music time) |
| `BeatGrid` | beats | `bpm`, `beat_times` array in music time |
| `PoseTrack` | pose_extract | `dancer_id`, `timestamps` (local), `landmarks` list of (33,3) arrays |
| `AngleSeries` | features | `canonical_id`, `run_index`, `t` (music grid), `angles` (T,8), `energy` (T,), `visibility` (T,) |
| `Finding` | compare | `kind`, `canonical_id`, `t_center`, `value`, `per_run` dict, `n_runs` |
| `AnalysisResult` | compare | `findings` (patterns), `one_offs` (single-run) |

---

## Tunable thresholds (in `compare.py`)

```python
TIMING_FLAG_S   = 0.08   # 80 ms timing lag before flagging
SHAPE_FLAG_RAD  = 0.35   # ~20° mean joint angle difference
HIT_FLAG_S      = 0.10   # 100 ms hit-to-beat offset
MIN_RUNS_FOR_PATTERN = 2 # deviation must appear in ≥ this many runs
VIS_GATE        = 0.5    # ignore beats where landmark visibility is below this
WINDOW_BEATS    = 2.0    # half-window size for timing cross-correlation (in beats)
```

These are first-guess values; the README notes they need tuning against real footage. The CLI comment in `compare.py` says they'll be exposed as CLI flags later.

---

## Known limitations / planned work

- **Identity swaps during occlusion** — the centroid tracker can swap dancer IDs when dancers cross closely. Planned fix: appearance embedding re-ID pass.
- **Cross-run dancer matching** — assumes dancers hold formation positions across runs. Manual mapping override is noted as a planned CLI option.
- **Lead/follow different choreo** — group-mean comparison is wrong for lead vs follow roles. Planned: per-role comparison mode (data model already supports it via `canonical_id`).
- **2D pose only** — depth-axis movement is noisy. Timing analysis is mostly fine; shape comparison is least reliable during turns.
- **Thresholds** — `TIMING_FLAG_S`, `SHAPE_FLAG_RAD`, etc. are untuned first guesses.
- **CLI threshold exposure** — `compare.py` has a TODO comment to expose thresholds as CLI flags.

---

## Running the app

```bash
# Setup (macOS)
brew install python@3.12 ffmpeg
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run
python -m dancesync.cli run1.mp4 run2.mp4 run3.mp4 --dancers 4 -o results/

# Options
--stride 2      # process every 2nd frame (~2x faster)
--no-clips      # skip ffmpeg clip cutting
--model path    # use pre-downloaded pose model (avoids auto-download)
```

### Validate without videos
```bash
PYTHONPATH=. python tests/test_synthetic.py
```

---

## Dependencies

| Package | Used for |
|---|---|
| `librosa` | mel spectrograms, beat tracking |
| `scipy` | cross-correlation (`correlate`, `find_peaks`) |
| `mediapipe` | pose landmark detection |
| `opencv-python` | video frame reading |
| `numpy` | everything |
| `soundfile` | (transitively required by librosa) |
| `ffmpeg` (system) | audio extraction, clip cutting |

---

## Output

- `results/report.txt` — human-readable focus windows, ranked by severity
- `results/report.json` — same data structured for tracking improvement across sessions
- `results/clips/window{N}_run{M}.mp4` — short video clips (±1.5 s padding) of each focus window from each run
