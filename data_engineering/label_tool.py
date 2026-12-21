"""Step 4: review and relabel crops with the keyboard.

    python -m data_engineering.label_tool                       # unreviewed crops, shuffled
    python -m data_engineering.label_tool --queue data/labels/queue.csv
    python -m data_engineering.label_tool --source rf_eye_color_bc6ji --label hazel --limit 200

Keys
  1 amber  2 blue  3 brown  4 gray  5 green  6 hazel   set the fine label (verified)
  d dark   i intermediate   l light                    coarse only (fine colour unclear)
  Enter / Space   accept the label shown                x  reject (not usable: blurry, closed, not an eye)
  s  skip         b  back one                           q / Esc  save and quit

Each decision is appended to data/labels/overrides.csv as soon as you make it
(the latest one per crop wins). Nothing in data/interim is modified, and you can stop anytime.
Rerun build_manifest afterwards.

Labelling guide: judge the iris ring, not the pupil or eyelashes. If you
hesitate between two fine colours for more than a second, use the coarse key.
"""

from __future__ import annotations

import argparse
import datetime as dt

import cv2
import numpy as np
import pandas as pd

from eyecolor.labels import (
    COARSE_CLASSES, FINE_CLASSES, FINE_TO_COARSE, STATUS_COARSE_ONLY, STATUS_REJECTED,
    STATUS_SOURCE, STATUS_UNSURE, STATUS_VERIFIED,
)

from .build_manifest import OVERRIDE_COLUMNS, apply_overrides, load_overrides
from .common import CROPS_CSV, DATA, MANIFEST_CSV, OVERRIDES_CSV, ROOT

FINE_KEYS = {ord(str(i + 1)): c for i, c in enumerate(FINE_CLASSES)}
COARSE_KEYS = {ord(c[0]): c for c in COARSE_CLASSES}
WINDOW = "label_tool"
PANEL = 360


def record_labels(decisions: list[dict], labeller: str) -> None:
    """Append decisions ({crop_id, fine, coarse, label_status}) to overrides.csv."""
    if not decisions:
        return
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    df = pd.DataFrame([{**d, "labeller": labeller, "timestamp": now} for d in decisions],
                      columns=OVERRIDE_COLUMNS)
    OVERRIDES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OVERRIDES_CSV, mode="a", header=not OVERRIDES_CSV.exists(), index=False)


def decision(crop_id: str, fine: str | None, coarse: str | None, status: str) -> dict:
    return {"crop_id": crop_id, "fine": fine, "coarse": coarse, "label_status": status}


def load_items(args) -> pd.DataFrame:
    df = pd.read_csv(MANIFEST_CSV) if MANIFEST_CSV.exists() else pd.read_csv(CROPS_CSV)
    df = apply_overrides(df, load_overrides())
    if args.queue:
        q = pd.read_csv(args.queue)
        df = df.set_index("crop_id").loc[[c for c in q["crop_id"] if c in set(df["crop_id"])]].reset_index()
    elif not args.all:
        df = df[df["label_status"].isin([STATUS_SOURCE, STATUS_UNSURE])]
    if args.source:
        df = df[df["source"].isin(args.source)]
    if args.label:
        df = df[(df["fine"] == args.label) | (df["coarse"] == args.label)]
    if args.shuffle and not args.queue:
        df = df.sample(frac=1, random_state=args.seed)
    return df.head(args.limit) if args.limit else df


def _fit(img: np.ndarray, h: int) -> np.ndarray:
    return cv2.resize(img, (max(1, round(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def render(row: pd.Series, i: int, n: int, pending: dict | None) -> np.ndarray:
    crop = cv2.imread(str(DATA / row["crop_path"]))
    raw = cv2.imread(str(ROOT / row["raw_path"]))
    left = _fit(crop, PANEL) if crop is not None else np.zeros((PANEL, PANEL, 3), np.uint8)
    right = _fit(raw, PANEL) if raw is not None else np.zeros((PANEL, PANEL, 3), np.uint8)
    right = right[:, : PANEL * 2]
    top = np.hstack([left, right])
    bar = np.full((96, top.shape[1], 3), 30, np.uint8)
    cur = pending or row
    label = f"{cur['fine'] if isinstance(cur['fine'], str) else '-'} / " \
            f"{cur['coarse'] if isinstance(cur['coarse'], str) else '-'}"
    lines = [
        f"[{i + 1}/{n}] {row['crop_id']}   source label: {row['raw_label']}",
        f"current: {label}  ({cur['label_status']})   flags: {row.get('flags') if isinstance(row.get('flags'), str) else ''}",
        "1 amber 2 blue 3 brown 4 gray 5 green 6 hazel | d/i/l coarse | Enter accept | x reject | s skip | b back | q quit",
    ]
    for k, t in enumerate(lines):
        cv2.putText(bar, t, (8, 24 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    return np.vstack([top, bar])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queue", help="CSV with a crop_id column (e.g. data/labels/queue.csv), in that order")
    p.add_argument("--all", action="store_true", help="include crops a human already reviewed")
    p.add_argument("--source", nargs="*", help="only these sources")
    p.add_argument("--label", help="only crops currently labelled with this fine or coarse class")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-shuffle", dest="shuffle", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--who", default="human", help="labeller name stored with each decision")
    args = p.parse_args(argv)

    items = load_items(args).reset_index(drop=True)
    if items.empty:
        print("nothing to label with these filters")
        return
    decided: dict[int, dict] = {}
    i = 0
    cv2.namedWindow(WINDOW)
    while 0 <= i < len(items):
        row = items.iloc[i]
        cv2.imshow(WINDOW, render(row, i, len(items), decided.get(i)))
        key = cv2.waitKey(0) & 0xFF
        cid = row["crop_id"]
        if key in (ord("q"), 27):
            break
        if key == ord("b"):
            i = max(0, i - 1)
            continue
        if key == ord("s"):
            i += 1
            continue
        if key in FINE_KEYS:
            f = FINE_KEYS[key]
            decided[i] = decision(cid, f, FINE_TO_COARSE[f], STATUS_VERIFIED)
        elif key in COARSE_KEYS:
            decided[i] = decision(cid, None, COARSE_KEYS[key], STATUS_COARSE_ONLY)
        elif key == ord("x"):
            decided[i] = decision(cid, None, None, STATUS_REJECTED)
        elif key in (13, 10, 32):
            if not isinstance(row["coarse"], str):
                continue  # nothing to accept; pick a label
            fine = row["fine"] if isinstance(row["fine"], str) else None
            decided[i] = decision(cid, fine, row["coarse"], STATUS_VERIFIED if fine else STATUS_COARSE_ONLY)
        else:
            continue
        record_labels([decided[i]], args.who)  # written immediately, so a crash loses nothing
        i += 1
    cv2.destroyAllWindows()
    print(f"saved {len(decided)} decisions to {OVERRIDES_CSV.relative_to(ROOT)}; rerun build_manifest")


if __name__ == "__main__":
    main()
