#!/usr/bin/env python3
"""Download open datasets for detection evaluation.

Only downloads datasets with public download links. Some datasets require manual
acceptance/portal download; those are listed as manual.

Usage:
  python3 scripts/fetch_datasets.py --list
  python3 scripts/fetch_datasets.py --dataset coco_wholebody --dataset aflw2000_3d
  python3 scripts/fetch_datasets.py --all-public
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"

# Public, directly downloadable files. Large archives are opt-in.
CATALOG = {
    "wflw_annotations": {
        "desc": "WFLW 98-point annotations (full test + largepose/illumination/occlusion/blur/expression/makeup/train).",
        "license": "CC BY-NC 4.0 (extended WFLW; opentrack/neuralnet-tracker-traincode/license.md). Non-commercial research only.",
        "url": "https://download.openmmlab.com/mmpose/datasets/wflw_annotations.tar",
        "dest": "wflw/wflw_annotations.tar",
        "size": "medium",
    },
    "coco_wholebody_val": {
        "desc": "COCO-WholeBody v1.0 val annotations (68 face keypoints + body/hand/foot).",
        "license": "COCO-WholeBody annotations: CC BY 4.0-style with repo research/non-commercial clause + commercial contact; images Flickr terms. Review before commercial use.",
        "url": "https://drive.google.com/uc?export=download&id=1N6VgwKnj8DeyGXCvp1eYgNbRmw6jdfrb",
        "dest": "coco_wholebody/coco_wholebody_val_v1.0.json",
        "size": "medium",
    },
    "coco_wholebody_train": {
        "desc": "COCO-WholeBody v1.0 train annotations.",
        "license": "COCO-WholeBody annotations: CC BY 4.0-style with repo research/non-commercial clause + commercial contact; images Flickr terms. Review before commercial use.",
        "url": "https://drive.google.com/uc?export=download&id=1thErEToRbmM9uLNi1JXXfOsaS5VK2FXf",
        "dest": "coco_wholebody/coco_wholebody_train_v1.0.json",
        "size": "large",
    },
}

MANUAL = {
    "lapa": {
        "desc": "LaPa face parsing + 106 landmarks (22k images).",
        "license": "CC BY-NC 4.0 (non-commercial research/teaching/personal experimentation).",
        "url": "https://github.com/jd-opensource/lapa-dataset",
    },
}

# Intentionally NOT downloaded: no clear public open-source license found.
UNVERIFIED = [
    "AFLW2000-3D / 300W-LP (3DDFA): license not stated",
    "MERL-RAV / COFW: research terms, no explicit open license",
    "COCO-WholeBody images: Flickr per-image terms (annotations only fetched)",
]

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    import re
    import http.cookiejar
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"})
    with opener.open(req, timeout=60) as r:
        data = r.read()
    # Google Drive virus-scan confirm flow.
    if data[:15].lstrip().startswith(b"<!DOCTYPE html") and b"confirm=" in data[:10000]:
        html = data.decode("utf-8", errors="ignore")
        mid = re.search(r'name="id"\s+value="([^"]+)"', html)
        mconf = re.search(r'name="confirm"\s+value="([^"]+)"', html)
        muuid = re.search(r'name="uuid"\s+value="([^"]+)"', html)
        mact = re.search(r'action="([^"]+)"', html)
        if mact and mconf:
            params = {"export": "download", "confirm": mconf.group(1)}
            if mid: params["id"] = mid.group(1)
            if muuid: params["uuid"] = muuid.group(1)
            dl = mact.group(1).replace("&amp;", "&")
            dl += ("&" if "?" in dl else "?") + urllib.parse.urlencode(params)
            print("  following Google Drive confirm")
            with opener.open(urllib.request.Request(dl, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}), timeout=180) as r:
                data = r.read()
    if data[:15].lstrip().startswith(b"<!DOCTYPE html"):
        raise RuntimeError(f"download returned HTML (confirm failed): {url}")
    tmp.write_bytes(data)
    print(f"  {len(data)/1e6:.1f} MB")
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dataset", action="append", default=[])
    ap.add_argument("--all-public", action="store_true", help="download small public files only")
    args = ap.parse_args()

    if args.list or (not args.dataset and not args.all_public):
        print("Public direct-download datasets:")
        for k, v in CATALOG.items():
            print(f"  {k:24} [{v['size']:5}] {v['desc']}")
            print(f"    url: {v['url']}")
            print(f"    license: {v['license']}")
        print("\nManual open-license datasets (download from source after reviewing terms):")
        for k, v in MANUAL.items():
            print(f"  {k:24} {v['desc']}")
            print(f"    url: {v['url']}")
            print(f"    license: {v['license']}")
        print("\nExcluded (license not verified as open):")
        for item in UNVERIFIED:
            print(f"  - {item}")
        return 0

    selected = list(args.dataset)
    if args.all_public:
        selected += [k for k, v in CATALOG.items() if v["size"] == "small"]
    if not selected:
        print("No datasets selected.", file=sys.stderr)
        return 2

    manifest = []
    for name in selected:
        item = CATALOG.get(name)
        if not item:
            print(f"unknown dataset: {name}", file=sys.stderr)
            return 2
        dest = DATASETS / item["dest"]
        if dest.exists():
            print(f"[skip] {name} -> {dest}")
        else:
            print(f"[get ] {name}")
            print(f"  license: {item['license']}")
            download(item["url"], dest)
        manifest.append({"name": name, "path": str(dest.relative_to(ROOT)), "sha256": sha256(dest), "url": item["url"], "license": item["license"]})
    (DATASETS / "manifests").mkdir(parents=True, exist_ok=True)
    out = DATASETS / "manifests" / "downloaded.json"
    existing = json.loads(out.read_text()) if out.exists() else []
    by = {e["name"]: e for e in existing}
    by.update({e["name"]: e for e in manifest})
    out.write_text(json.dumps(list(by.values()), indent=2) + "\n")
    print(f"manifest: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
