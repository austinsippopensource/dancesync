"""dancesync CLI.

Usage:
    python -m dancesync.cli run1.mp4 run2.mp4 run3.mp4 --dancers 4 -o results/

Pipeline: audio sync -> beat grid -> pose extraction -> features ->
cross-run analysis -> report + clips.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from . import audio_sync, beats, compare, features, pose_extract, report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dancesync")
    p.add_argument("videos", nargs="+", help="2+ videos of the same routine")
    p.add_argument("--dancers", type=int, required=True, help="number of dancers in frame")
    p.add_argument("-o", "--out", default="dancesync_results")
    p.add_argument("--stride", type=int, default=1,
                   help="process every Nth frame (2-3 = faster, slightly coarser)")
    p.add_argument("--no-clips", action="store_true")
    p.add_argument("--model", default=None, help="path to pose_landmarker .task file")
    args = p.parse_args(argv)

    if len(args.videos) < 2:
        p.error("need at least 2 runs to find patterns")

    t0 = time.time()
    print(f"[1/5] Syncing {len(args.videos)} runs via audio...")
    alignments = audio_sync.align_runs(args.videos)
    for a in alignments:
        print(f"      {a.video}: offset {a.offset_s:+.3f}s")

    print("[2/5] Detecting beats...")
    ref_audio = audio_sync.extract_audio(args.videos[0])
    grid_beats = beats.detect_beats(ref_audio)
    print(f"      tempo ~{grid_beats.bpm:.1f} BPM, {len(grid_beats.beat_times)} beats")

    print("[3/5] Extracting poses (this is the slow part)...")
    runs = []
    for i, v in enumerate(args.videos):
        print(f"      run {i + 1}/{len(args.videos)}: {v}")
        runs.append(pose_extract.extract_poses(v, args.dancers,
                                               model_path=args.model,
                                               stride=args.stride))
    mappings = pose_extract.match_dancers_across_runs(runs)

    print("[4/5] Building features and analyzing...")
    all_series, t_lo, t_hi = [], np.inf, -np.inf
    for r, (tracks, mapping, align) in enumerate(zip(runs, mappings, alignments)):
        for tid, tr in tracks.items():
            ts, _ = tr.as_arrays()
            t_lo = min(t_lo, ts[0] + align.offset_s)
            t_hi = max(t_hi, ts[-1] + align.offset_s)
    grid = features.make_grid(max(0.0, t_lo), t_hi)
    for r, (tracks, mapping, align) in enumerate(zip(runs, mappings, alignments)):
        for tid, tr in tracks.items():
            ts, lms = tr.as_arrays()
            all_series.append(features.build_angle_series(
                ts, lms, align.offset_s, mapping[tid], r, grid))

    result = compare.analyze(all_series, grid_beats, args.dancers, len(args.videos))

    print("[5/5] Writing report" + ("" if args.no_clips else " and cutting clips") + "...")
    path = report.write_report(result, alignments, args.out,
                               make_clips=not args.no_clips)
    print(f"\nDone in {time.time() - t0:.0f}s. Report: {path}")
    print(f"Patterned findings: {len(result.findings)} | one-offs: {len(result.one_offs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
