# dancesync

Cross-run dance unity analysis. Film your routine 2+ times, and dancesync
finds **patterns** of timing and pose disunity — moments where the same
dancer is consistently early/late vs the group or the music, or holds a
measurably different shape — then cuts short clips of each problem spot
so the team knows exactly what to drill.

Works on macOS and Windows. Pure Python, CPU-only, no GPU required.

## How it works

1. **Audio sync** — runs are aligned by cross-correlating mel spectrograms
   of the music, so all runs share one "music clock" (frame-accurate, no
   need to start the camera at the same moment).
2. **Beat grid** — librosa beat tracking on the music.
3. **Pose extraction** — MediaPipe multi-person PoseLandmarker, with a
   centroid tracker for dancer identity within a run; dancers are matched
   across runs by stage position.
4. **Features** — poses are centered on the hips and scaled by torso
   length, then reduced to 8 joint angles, so body size and camera
   distance don't matter.
5. **Analysis** — per beat: each dancer's motion is cross-correlated
   against the group (timing lag), compared at the beat (pose shape), and
   motion-energy drops ("hits") are compared to the beat grid.
   A deviation becomes a **finding** only if it recurs with the same sign
   across runs. One-run flubs are reported separately at low priority.
6. **Report** — findings merge into focus windows, ranked by severity,
   with clips cut from every run, plus `report.json` for tracking
   improvement across sessions.

## Setup (macOS)

```bash
brew install python@3.12 ffmpeg
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Setup (Windows)

Install Python 3.12 from python.org and ffmpeg (e.g. `winget install ffmpeg`),
then:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python -m dancesync.cli run1.mp4 run2.mp4 run3.mp4 --dancers 4 -o results/
```

Options:
- `--stride 2` process every 2nd frame (~2x faster, fine for timing analysis)
- `--no-clips` skip clip cutting
- `--model path/to/pose_landmarker_full.task` use a pre-downloaded model
  (otherwise downloaded automatically on first run, ~9 MB)

Output: `results/report.txt`, `results/report.json`, `results/clips/`.

## Validate without videos

```bash
PYTHONPATH=. python tests/test_synthetic.py
```

Verifies sync recovery (<50 ms error) and that a synthetic dancer with a
consistent 100 ms lag is flagged as a pattern while a one-run flub is not.

## Filming guidance (matters more than the code)

- Same camera position/angle for all runs of a session.
- Camera on a tripod, full bodies in frame, dancers not heavily overlapping
  the lens axis. Front-on, slightly elevated is ideal.
- Music clearly audible in the recording (it's the sync signal).

## Known limitations (v0)

- Identity tracking through heavy occlusion (close partner work) is the
  weak spot; the centroid tracker can swap IDs when dancers cross. A
  re-ID pass (appearance embedding) is the planned fix.
- Cross-run dancer matching assumes dancers keep formation positions.
- Lead/follow with *different* choreo: group-mean comparison is wrong
  there; per-role comparison (lead-to-lead across runs) is the planned
  mode — the data model already supports it.
- 2D pose: depth-axis movement reads as noisy. Timing analysis is mostly
  unaffected; shape comparison is least reliable during turns.
- Thresholds (80 ms timing, ~20° shape) are first guesses — tune against
  real footage.
