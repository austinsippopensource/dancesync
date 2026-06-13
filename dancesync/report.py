"""Turn findings into something a dance team can act on:

- merge nearby findings into "focus windows"
- cut a short clip from each run at each focus window (ffmpeg)
- write report.json (for tracking improvement across sessions)
  and report.txt (human-readable)
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .compare import AnalysisResult, Finding

CLIP_PAD_S = 1.5
MERGE_GAP_S = 2.0


def merge_into_windows(findings: list[Finding]) -> list[dict]:
    """Group findings that are close in time into focus windows."""
    if not findings:
        return []
    findings = sorted(findings, key=lambda f: f.t_center)
    windows: list[dict] = []
    cur = {"t_start": findings[0].t_center, "t_end": findings[0].t_center,
           "findings": [findings[0]]}
    for f in findings[1:]:
        if f.t_center - cur["t_end"] <= MERGE_GAP_S:
            cur["t_end"] = f.t_center
            cur["findings"].append(f)
        else:
            windows.append(cur)
            cur = {"t_start": f.t_center, "t_end": f.t_center, "findings": [f]}
    windows.append(cur)
    for w in windows:
        w["severity"] = float(np.mean([abs(f.value) for f in w["findings"]]))
        w["dancers"] = sorted({f.canonical_id for f in w["findings"]})
    return sorted(windows, key=lambda w: -w["severity"])


def cut_clip(video: str | Path, music_t_start: float, music_t_end: float,
             run_offset_s: float, out_path: str | Path) -> None:
    """Cut a clip; converts music time back to this video's local time."""
    local_start = max(0.0, music_t_start - run_offset_s - CLIP_PAD_S)
    duration = (music_t_end - music_t_start) + 2 * CLIP_PAD_S
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{local_start:.2f}", "-i", str(video),
        "-t", f"{duration:.2f}", "-c:v", "libx264", "-preset", "fast",
        "-c:a", "aac", str(out_path),
    ]
    subprocess.run(cmd, check=True)


def _describe(f: Finding) -> str:
    d = f.canonical_id + 1
    t = f.t_center
    if f.kind == "timing":
        direction = "late" if f.value > 0 else "early"
        return (f"[{t:7.2f}s] Dancer {d}: consistently {abs(f.value)*1000:.0f} ms "
                f"{direction} vs group ({f.n_runs} runs)")
    if f.kind == "shape":
        deg = np.degrees(f.value)
        return (f"[{t:7.2f}s] Dancer {d}: pose differs from group by ~{deg:.0f}° "
                f"({f.detail}, {f.n_runs} runs)")
    direction = "behind" if f.value > 0 else "ahead of"
    return (f"[{t:7.2f}s] Dancer {d}: hits {abs(f.value)*1000:.0f} ms "
            f"{direction} the beat ({f.n_runs} runs)")


def write_report(result: AnalysisResult, alignments, out_dir: str | Path,
                 make_clips: bool = True) -> Path:
    out = Path(out_dir)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    windows = merge_into_windows(result.sorted_findings())

    lines = ["DANCESYNC REPORT", "=" * 50, "",
             f"Patterned findings (recur across runs): {len(result.findings)}",
             f"One-off deviations (single run): {len(result.one_offs)}", ""]
    json_windows = []
    for i, w in enumerate(windows, 1):
        lines.append(f"FOCUS WINDOW {i}  —  {w['t_start']:.1f}s to {w['t_end']:.1f}s "
                     f"(severity {w['severity']:.3f})")
        for f in w["findings"]:
            lines.append("  " + _describe(f))
        clip_files = []
        if make_clips:
            for ra in alignments:
                run_i = alignments.index(ra)
                clip = out / "clips" / f"window{i:02d}_run{run_i + 1}.mp4"
                try:
                    cut_clip(ra.video, w["t_start"], w["t_end"], ra.offset_s, clip)
                    clip_files.append(str(clip))
                except subprocess.CalledProcessError:
                    pass
            if clip_files:
                lines.append(f"  clips: {', '.join(Path(c).name for c in clip_files)}")
        lines.append("")
        json_windows.append({
            "t_start": w["t_start"], "t_end": w["t_end"],
            "severity": w["severity"], "dancers": w["dancers"],
            "findings": [asdict(f) for f in w["findings"]],
            "clips": clip_files,
        })

    if result.one_offs:
        lines.append("ONE-OFF DEVIATIONS (lower priority)")
        for f in sorted(result.one_offs, key=lambda f: f.t_center)[:20]:
            lines.append("  " + _describe(f))

    (out / "report.txt").write_text("\n".join(lines))
    (out / "report.json").write_text(json.dumps({
        "windows": json_windows,
        "n_pattern_findings": len(result.findings),
        "n_one_offs": len(result.one_offs),
    }, indent=2, default=float))
    return out / "report.txt"
