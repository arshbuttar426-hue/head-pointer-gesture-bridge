# COCO-WholeBody v1.0 detection geometry report

- Valid face annotations: **2011**
- License: CC BY 4.0-style annotations; repo states research/non-commercial + commercial contact; images Flickr terms

| Metric | p1 | p5 | median | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| nose_tip_norm_x | -0.0599 | -0.0041 | 0.4633 | 0.9086 | 0.977 |
| nose_tip_norm_y | 0.1994 | 0.2806 | 0.4063 | 0.5716 | 0.6844 |
| eye_aspect_ratio | 0.0076 | 0.0398 | 0.2537 | 0.4427 | 0.6384 |
| mouth_open_ratio | 0.1341 | 0.1818 | 0.3493 | 1.0392 | 1.8939 |
| eye_sep_over_face_width | 0.0517 | 0.0982 | 0.2214 | 0.2857 | 0.313 |
| nose_offset_over_eye_sep | -2.5517 | -1.2836 | 0.0125 | 1.1329 | 2.3281 |
| face_diagonal_px | 14.0305 | 17.75 | 44.9085 | 154.3265 | 259.2424 |

Use: generous geometry guards from p1–p99 reject impossible landmark jumps without blocking wide poses; thresholds for eye/mouth calibration stay user-tuned.
