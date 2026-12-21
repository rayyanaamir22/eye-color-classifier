"""Step 2: turn every raw image into preprocessed iris crops.

    python -m data_engineering.crop                 # new images only
    python -m data_engineering.crop --only webcam_test --force

Writes PNG crops to data/interim/crops/<source>/ and one row per crop to
data/interim/crops.csv. A full-face image gives two crops (left, right);
a close-up eye photo gives one. Images where nothing usable is found are
still recorded (usable=False) so reports can show what was lost.
"""

from __future__ import annotations

import argparse
import hashlib
import json

import cv2
import pandas as pd

from eyecolor.labels import STATUS_SOURCE, STATUS_UNSURE, is_dropped, normalize_label, split_label
from eyecolor.preprocess import IrisExtractor, load_rgb

from .common import CROPS_CSV, CROPS_DIR, DATA, ROOT, iter_labelled_images, load_sources, source_dir

COLUMNS = [
    "crop_id", "crop_path", "source", "raw_path", "raw_sha1", "raw_label", "fine", "coarse",
    "label_status", "side", "method", "radius_px", "openness", "coverage", "wb_method",
    "gains", "flags", "usable",
]


def _sha1(path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def process_source(src: dict, extractor: IrisExtractor, done: set[str]) -> list[dict]:
    rows = []
    mapping = src.get("label_map") or {}
    out_dir = CROPS_DIR / src["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    images = list(iter_labelled_images(source_dir(src)))
    for i, (path, raw_label) in enumerate(images, 1):
        raw_rel = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        if raw_rel in done:
            continue
        if is_dropped(raw_label, mapping):
            continue
        canon = normalize_label(raw_label, mapping)
        fine, coarse = split_label(canon)
        status = STATUS_SOURCE if canon else STATUS_UNSURE
        rgb = load_rgb(path)
        if rgb is None:
            print(f"    unreadable: {raw_rel}")
            continue
        sha = _sha1(path)
        for c in extractor.extract(rgb, use_face=src.get("locate", "auto") != "eye_crops"):
            crop_id = f"{src['name']}/{sha[:16]}_{c.eye.side}"
            crop_path = CROPS_DIR / f"{crop_id}.png"
            cv2.imwrite(str(crop_path), cv2.cvtColor(c.image, cv2.COLOR_RGB2BGR))
            rows.append({
                "crop_id": crop_id,
                "crop_path": str(crop_path.relative_to(DATA)),
                "source": src["name"],
                "raw_path": raw_rel,
                "raw_sha1": sha,
                "raw_label": raw_label,
                "fine": fine,
                "coarse": coarse,
                "label_status": status,
                "side": c.eye.side,
                "method": c.eye.method,
                "radius_px": round(c.eye.radius, 2),
                "openness": None if c.eye.openness is None else round(c.eye.openness, 3),
                "coverage": round(c.coverage, 3),
                "wb_method": c.wb_method,
                "gains": json.dumps([round(g, 3) for g in c.gains]),
                "flags": ",".join(c.flags),
                "usable": c.usable,
            })
        if i % 200 == 0:
            print(f"    {src['name']}: {i}/{len(images)}")
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="*", help="source names to process")
    p.add_argument("--force", action="store_true", help="recrop images already in crops.csv")
    p.add_argument("--size", type=int, default=224, help="crop size in pixels (train-time resize is separate)")
    args = p.parse_args(argv)

    sources = [s for s in load_sources() if not args.only or s["name"] in args.only]
    existing = pd.read_csv(CROPS_CSV) if CROPS_CSV.exists() else pd.DataFrame(columns=COLUMNS)
    if args.force:
        existing = existing[~existing["source"].isin([s["name"] for s in sources])]
    done = set(existing["raw_path"])

    new_rows = []
    with IrisExtractor(out_size=args.size) as ex:
        for src in sources:
            if not source_dir(src).exists():
                print(f"  {src['name']}: no data, run ingest first")
                continue
            rows = process_source(src, ex, done)
            print(f"  {src['name']}: {len(rows)} new crops")
            new_rows += rows

    parts = [d for d in (existing, pd.DataFrame(new_rows, columns=COLUMNS)) if not d.empty]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
    df = df.drop_duplicates("crop_id", keep="last")
    CROPS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CROPS_CSV, index=False)
    usable = df["usable"].astype(bool)
    print(f"crops.csv: {len(df)} crops, {usable.sum()} usable, by method: "
          f"{df.loc[usable, 'method'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
