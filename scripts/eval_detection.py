#!/usr/bin/env python3
"""Summarize detection JSONL recorded from camera mode.

Expected JSONL row (one per frame):
  {"t_ms":..., "face_found":..., "nose_visible":..., "eyes_usable":..., "mouth_open":..., "yaw_deg":..., "pitch_deg":..., "roll_deg":..., "face_confidence":..., "frame_luma":..., "enhanced":..., "nose_x":..., "nose_y":...}
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def pct(n: int, d: int) -> float:
    return (100.0 * n / d) if d else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", type=Path)
    args = ap.parse_args()
    rows = []
    for line in args.jsonl.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    if not rows:
        print("no rows")
        return 1

    n = len(rows)
    face = sum(1 for r in rows if r.get("face_found"))
    nose = sum(1 for r in rows if r.get("nose_visible"))
    def _eyes_usable(r):
        if "eyes_usable" in r:
            return bool(r["eyes_usable"])
        return bool(r.get("left_visible")) and bool(r.get("right_visible"))

    eyes = sum(1 for r in rows if _eyes_usable(r))
    enhanced = sum(1 for r in rows if r.get("enhanced"))
    low_light = sum(1 for r in rows if float(r.get("frame_luma", 255)) <= 55)

    jumps = []
    dropouts = 0
    current_dropout = 0
    max_dropout = 0
    last = None
    for r in rows:
        if r.get("nose_visible"):
            if last is not None:
                jumps.append(math.hypot(float(r["nose_x"]) - last[0], float(r["nose_y"]) - last[1]))
            last = (float(r["nose_x"]), float(r["nose_y"]))
            if current_dropout:
                dropouts += 1
            current_dropout = 0
        else:
            current_dropout += 1
            max_dropout = max(max_dropout, current_dropout)
            last = None

    def bin_rate(key, pred):
        m = [r for r in rows if pred(r)]
        return len(m), pct(sum(1 for r in m if r.get(key)), len(m))

    print(f"frames={n}")
    print(f"face_found={face} ({pct(face,n):.1f}%)")
    print(f"nose_visible={nose} ({pct(nose,n):.1f}%)")
    print(f"eyes_usable={eyes} ({pct(eyes,n):.1f}%)")
    print(f"low_light_frames={low_light} ({pct(low_light,n):.1f}%) enhanced={enhanced}")
    if jumps:
        s = sorted(jumps)
        mid = s[len(s)//2]
        p95 = s[min(len(s)-1, int(len(s)*0.95))]
        print(f"nose_jump_norm median={mid:.4f} p95={p95:.4f} max={max(jumps):.4f}")
    print(f"nose_dropout_episodes={dropouts} max_dropout_frames={max_dropout}")

    for lo, hi, label in [(0,15,'0-15'),(15,30,'15-30'),(30,45,'30-45'),(45,90,'45-90')]:
        m = [r for r in rows if r.get('face_found') and lo <= abs(float(r.get('yaw_deg',0))) < hi]
        if m:
            print(f"yaw {label}: n={len(m)} nose={pct(sum(1 for r in m if r.get('nose_visible')),len(m)):.1f}% eyes={pct(sum(1 for r in m if _eyes_usable(r)),len(m)):.1f}%")
    for lo, hi, label in [(0,40,'dark'),(40,80,'dim'),(80,256,'ok')]:
        m = [r for r in rows if lo <= float(r.get('frame_luma',0)) < hi]
        if m:
            print(f"luma {label}: n={len(m)} face={pct(sum(1 for r in m if r.get('face_found')),len(m)):.1f}% nose={pct(sum(1 for r in m if r.get('nose_visible')),len(m)):.1f}%")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
