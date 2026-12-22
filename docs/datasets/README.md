# Detection dataset reports

Generated from open-license facial landmark annotations (see `datasets/README.md`):

- `wflw_report.md` — WFLW 98-point: full test + large pose, illumination, occlusion, blur, expression, makeup, train.
- `coco_wholebody_report.md` — COCO-WholeBody v1.0 val 68-point cross-check.

These reports provide the geometry priors in `smart_click/detection_priors.py`:
- Nose tip normalized to face box: WFLW large-pose p1..p99 = `x 0.156..0.859`, `y 0.396..0.731`; guard uses `[0.05, 0.95] × [0.15, 0.85]`.
- Eye aspect ratio: closed p5 ≈ `0.002`, open median ≈ `0.30–0.34`; calibration still tunes per-user threshold.
- Mouth ratio: neutral median ≈ `0.37–0.39`, expression median ≈ `0.78`; calibration tunes `mouth_open_min`.
- Jump guard scales with apparent face width (2.0× face width) so distance changes don't cause false rejections.
