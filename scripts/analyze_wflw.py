#!/usr/bin/env python3
"""Analyze WFLW 98-point annotations across hard subsets (open CC BY-NC 4.0)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
ANNS = ROOT / "datasets/wflw/annotations"


def pct(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def dist(values):
    if not values:
        return {"n": 0}
    return {"n": len(values), "p1": round(pct(values,1),4), "p5": round(pct(values,5),4),
            "p50": round(pct(values,50),4), "p95": round(pct(values,95),4), "p99": round(pct(values,99),4)}


def analyze(path: Path):
    data = json.loads(path.read_text())
    nose_nx, nose_ny = [], []
    nose_vis = []
    eye_ratios = []
    mouth_ratios = []
    nose_offset = []
    face_sizes = []
    for a in data.get("annotations", []):
        k = a.get("keypoints", [])
        b = a.get("bbox", [])
        if len(k) != 294 or len(b) != 4:
            continue
        bx, by, bw, bh = [float(v) for v in b]
        if bw <= 0 or bh <= 0:
            continue
        pts = [(float(k[3*i]), float(k[3*i+1]), float(k[3*i+2])) for i in range(98)]
        face_sizes.append(math.hypot(bw, bh))
        # WFLW 98-point layout (Dynaface / SPIGA):
        # 51-54 bridge, 55-59 nose base, 60-67 right eye, 68-75 left eye,
        # 76-87 outer lips.
        nose_pts = pts[55:60]
        tip_x = sum(p[0] for p in nose_pts) / 5.0
        tip_y = sum(p[1] for p in nose_pts) / 5.0
        nose_nx.append((tip_x - bx) / bw)
        nose_ny.append((tip_y - by) / bh)
        nose_vis.append(sum(1 for p in pts[54:58] if p[2] > 0) / 4.0)
        for ids in ((60,61,62,64,66,67), (68,69,70,72,74,75)):
            outer, inner = pts[ids[0]], pts[ids[3]]
            h = abs(inner[0] - outer[0])
            v = abs(pts[ids[2]][1] - pts[ids[4]][1])
            if h > 1:
                eye_ratios.append(v / h)
        # Outer lips: corners 76,82; upper/lower midpoint 79,85.
        w = abs(pts[82][0] - pts[76][0])
        h = abs(pts[85][1] - pts[79][1])
        if w > 1:
            mouth_ratios.append(h / w)
        # Eye midpoint and nose horizontal pose proxy.
        ex = (pts[62][0] + pts[64][0] + pts[70][0] + pts[72][0]) / 4.0
        sep = max(abs(pts[64][0] - pts[72][0]), 1e-6)
        nose_offset.append((tip_x - ex) / sep)
    return {
        "subset": path.stem.replace("face_landmarks_wflw_", ""),
        "annotations": len(nose_nx),
        "nose_tip_norm_x": dist(nose_nx),
        "nose_tip_norm_y": dist(nose_ny),
        "nose_landmark_visibility": round(sum(nose_vis)/max(1,len(nose_vis)), 4),
        "eye_aspect_ratio": dist(eye_ratios),
        "mouth_open_ratio": dist(mouth_ratios),
        "nose_offset_over_eye_sep": dist(nose_offset),
        "face_diagonal_px": dist(face_sizes),
    }


def main() -> int:
    out = ROOT / "docs/datasets/wflw_report.json"
    files = sorted(ANNS.glob("face_landmarks_wflw_*.json"))
    if not files:
        print(f"no WFLW annotations in {ANNS}")
        return 1
    report = [analyze(f) for f in files]
    out.write_text(json.dumps(report, indent=2) + "\n")
    md = ["# WFLW detection geometry report", "",
          "Source: [WFLW](https://wywu.github.io/projects/LAB/WFLW.html) / [OpenMMLab mirror](https://download.openmmlab.com/mmpose/datasets/wflw_annotations.tar).",
          "License: CC BY-NC 4.0 for extended WFLW / LaPa (see `opentrack/neuralnet-tracker-traincode/license.md`); non-commercial research use only.",
          "", "| Subset | n | nose x p1..p99 | nose y p1..p99 | nose vis | eye AR p50 | mouth p50/p95 | face diag p50 |",
          "|---|---:|---|---|---:|---:|---|---:|"]
    for r in report:
        nx, ny, ear, mo, fd = r["nose_tip_norm_x"], r["nose_tip_norm_y"], r["eye_aspect_ratio"], r["mouth_open_ratio"], r["face_diagonal_px"]
        md.append(f"| {r['subset']} | {r['annotations']} | {nx['p1']}..{nx['p99']} | {ny['p1']}..{ny['p99']} | {r['nose_landmark_visibility']:.3f} | {ear['p50']} | {mo['p50']}/{mo['p95']} | {fd['p50']} |")
    md += ["", "Use: hard-slice nose x/y ranges set geometry reject bounds; eye/mouth ranges validate calibration defaults; pose offset bounds inform jump rejection."]
    (out.with_suffix(".md")).write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
