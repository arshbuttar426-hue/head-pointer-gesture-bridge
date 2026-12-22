# Datasets (open-source only)

Open-license datasets used to derive and verify detection geometry guards.
**No closed or license-unverified datasets are downloaded.**

## Acquired

| Dataset | Files | License / terms | Use |
|---|---|---|---|
| **WFLW** (98 landmarks, hard slices: large pose, illumination, occlusion, blur, expression, makeup) | `wflw/wflw_annotations.tar` (~40 MB, extracted) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for extended WFLW (see `opentrack/neuralnet-tracker-traincode/license.md`); non-commercial | Nose/eye/mouth geometry priors across hard conditions |
| **COCO-WholeBody v1.0 val** (68 face keypoints) | `coco_wholebody/coco_wholebody_val_v1.0.json` (133 MB) | Annotations: CC BY 4.0-style with repo research/non-commercial + commercial contact; images Flickr terms (images not downloaded) | Independent cross-dataset geometry validation |

## Excluded (license not verified as open)
- AFLW2000-3D / 300W-LP — no public license statement found.
- MERL-RAV, COFW — research terms, no explicit open license.
- COCO-WholeBody images — per-image Flickr terms; only annotations were fetched.
- LaPa (CC BY-NC 4.0) — manual download from official Google Drive/Baidu; not fetched automatically.

## Reproduce
```sh
python3 scripts/fetch_datasets.py --list
python3 scripts/fetch_datasets.py --dataset wflw_annotations --dataset coco_wholebody_val
python3 scripts/analyze_wflw.py
python3 scripts/analyze_datasets.py
python3 scripts/eval_detection.py captures/hard_cases.jsonl
```

## Results
- `docs/datasets/wflw_report.md` / `.json` — WFLW hard-slice geometry.
- `docs/datasets/coco_wholebody_report.md` / `.json` — independent cross-check.
- `smart_click/detection_priors.py` — generous nose box + face-size-scaled jump guards derived from both reports.

Raw dataset files are gitignored. Personal camera captures are local-only.
