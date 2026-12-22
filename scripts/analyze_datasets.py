#!/usr/bin/env python3
"""Analyze open facial-landmark datasets to derive detection geometry priors.

Currently supports COCO-WholeBody v1.0 annotation JSON (CC BY 4.0-style per repo
terms; research/non-commercial). Produces a markdown report and a small JSON of
robust percentile ranges for nose/eye/mouth geometry.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def pct(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def dist(values):
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "p1": round(pct(values, 1), 4),
        "p5": round(pct(values, 5), 4),
        "p50": round(pct(values, 50), 4),
        "p95": round(pct(values, 95), 4),
        "p99": round(pct(values, 99), 4),
    }


def analyze_coco_wholebody(path: Path):
    data = json.loads(path.read_text())
    nose_nx, nose_ny = [], []
    nose_v = []
    eye_ratios = []
    mouth_ratios = []
    eye_sep_norm = []
    yaw_proxy = []
    face_sizes = []
    for a in data.get("annotations", []):
        k = a.get("face_kpts", [])
        box = a.get("face_box", [])
        if len(k) != 204 or len(box) != 4:
            continue
        bx, by, bw, bh = [float(v) for v in box]
        if bw <= 0 or bh <= 0:
            continue
        face_sizes.append(math.hypot(bw, bh))
        pts = [(float(k[3 * i]), float(k[3 * i + 1]), float(k[3 * i + 2])) for i in range(68)]
        nx, ny, nv = pts[30]
        nose_nx.append((nx - bx) / bw)
        nose_ny.append((ny - by) / bh)
        nose_v.append(nv)
        if nv > 0:
            # Horizontal eye separation relative to face box width: proxy for yaw/pose.
            le = pts[39]
            re = pts[42]
            eye_sep_norm.append(abs(le[0] - re[0]) / bw)
            # Nose offset from eye midpoint, normalized by eye separation: pose/asymmetry signal.
            mid = (le[0] + re[0]) / 2.0
            sep = max(abs(le[0] - re[0]), 1e-6)
            yaw_proxy.append((nx - mid) / sep)
        # Eye aspect ratio (vertical/horizontal) for each eye.
        for ids in ((36, 37, 38, 39, 40, 41), (42, 43, 44, 45, 46, 47)):
            p = [pts[i] for i in ids]
            h = abs(p[3][0] - p[0][0])
            v = (abs(p[1][1] - p[5][1]) + abs(p[2][1] - p[4][1])) / 2.0
            if h > 1:
                eye_ratios.append(v / h)
        # Outer lips vertical / horizontal ratio.
        lips = [pts[48 + i] for i in range(12)]
        w = abs(lips[6][0] - lips[0][0])
        h = (abs(lips[3][1] - lips[9][1]) + abs(lips[2][1] - lips[10][1]) + abs(lips[4][1] - lips[8][1])) / 3.0
        if w > 1:
            mouth_ratios.append(h / w)

    result = {
        "dataset": "COCO-WholeBody v1.0 val annotations",
        "license": "CC BY 4.0-style annotations; repo states research/non-commercial + commercial contact; images Flickr terms",
        "valid_faces": len(nose_nx),
        "nose_tip_norm_x": dist(nose_nx),
        "nose_tip_norm_y": dist(nose_ny),
        "nose_visible_fraction": sum(1 for v in nose_v if v > 0) / max(1, len(nose_v)),
        "eye_aspect_ratio": dist(eye_ratios),
        "mouth_open_ratio": dist(mouth_ratios),
        "eye_sep_over_face_width": dist(eye_sep_norm),
        "nose_offset_over_eye_sep": dist(yaw_proxy),
        "face_diagonal_px": dist(face_sizes),
    }
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", type=Path, default=ROOT / "datasets/coco_wholebody/coco_wholebody_val_v1.0.json")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/datasets/coco_wholebody_report.json")
    args = ap.parse_args()
    if not args.coco.exists():
        print(f"missing {args.coco}")
        return 1
    result = analyze_coco_wholebody(args.coco)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    md = ["# COCO-WholeBody v1.0 detection geometry report", "",
          f"- Valid face annotations: **{result['valid_faces']}**",
          f"- License: {result['license']}", "",
          "| Metric | p1 | p5 | median | p95 | p99 |",
          "|---|---:|---:|---:|---:|---:|"]
    for k in ("nose_tip_norm_x", "nose_tip_norm_y", "eye_aspect_ratio", "mouth_open_ratio",
              "eye_sep_over_face_width", "nose_offset_over_eye_sep", "face_diagonal_px"):
        d = result[k]
        md.append(f"| {k} | {d['p1']} | {d['p5']} | {d['p50']} | {d['p95']} | {d['p99']} |")
    md += ["", "Use: generous geometry guards from p1–p99 reject impossible landmark jumps without blocking wide poses; thresholds for eye/mouth calibration stay user-tuned."]
    (args.out.with_suffix(".md")).write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
