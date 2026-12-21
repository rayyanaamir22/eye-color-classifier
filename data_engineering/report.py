"""Step 6: see what the dataset looks like, and build review queues.

    python -m data_engineering.report                      # counts -> data/reports/summary.md
    python -m data_engineering.report --grids              # sample crop grids per label
    python -m data_engineering.report --queue-conflicts    # duplicate groups that disagree -> queue.csv
    python -m data_engineering.report --queue-predictions runs/fast/predictions.csv --min-conf 0.8

Grids (data/reports/grids/<source>__<label>.png) are numbered tiles with a
matching .csv mapping tile number -> crop_id, so a reviewer (you or Claude)
can say "tiles 3, 17 are actually green" and the labels can be recorded.

A predictions CSV needs columns crop_id, pred_coarse, confidence (pred_fine
optional). Crops where a trained model confidently disagrees with the
current label go into the queue, most confident first.
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

from eyecolor.labels import COARSE_CLASSES, FINE_CLASSES

from .build_manifest import apply_overrides, load_overrides
from .common import CONFLICTS_CSV, CROPS_CSV, DATA, MANIFEST_CSV, QUEUE_CSV, REPORTS, ROOT, load_sources

TILE = 112
COLS = 8


def load_table() -> pd.DataFrame:
    df = pd.read_csv(MANIFEST_CSV) if MANIFEST_CSV.exists() else pd.read_csv(CROPS_CSV)
    return apply_overrides(df, load_overrides())


def summary(df: pd.DataFrame) -> str:
    licences = {s["name"]: s.get("license", "unknown") for s in load_sources(enabled_only=False)}
    out = ["# Dataset summary", ""]
    out += ["## Sources", "", "| source | licence | crops | usable |", "|---|---|---|---|"]
    for src, g in df.groupby("source"):
        out.append(f"| {src} | {licences.get(src, '?')} | {len(g)} | {int(g['usable'].astype(bool).sum())} |")
    for col, order in (("coarse", COARSE_CLASSES), ("fine", FINE_CLASSES)):
        t = pd.crosstab(df["source"], df[col].fillna("(none)"), margins=True)
        t = t[[c for c in (*order, "(none)", "All") if c in t.columns]]
        out += ["", f"## {col.title()} labels by source", "", t.to_markdown()]
    out += ["", "## Label status", "", pd.crosstab(df["source"], df["label_status"], margins=True).to_markdown()]
    if "split" in df:
        out += ["", "## Splits", "", pd.crosstab(df["split"], df["coarse"].fillna("(none)"), margins=True).to_markdown()]
    flags = df["flags"].dropna().str.split(",").explode().value_counts()
    out += ["", "## Quality flags", "", flags.to_frame("crops").to_markdown()]
    return "\n".join(out) + "\n"


def write_grids(df: pd.DataFrame, per_grid: int, seed: int) -> None:
    gdir = REPORTS / "grids"
    gdir.mkdir(parents=True, exist_ok=True)
    df = df[df["usable"].astype(bool)].copy()
    df["_label"] = df["fine"].fillna(df["coarse"]).fillna("unlabelled")
    for (src, label), g in df.groupby(["source", "_label"]):
        g = g.sample(min(per_grid, len(g)), random_state=seed).reset_index(drop=True)
        rows = int(np.ceil(len(g) / COLS))
        canvas = np.full((rows * TILE, COLS * TILE, 3), 255, np.uint8)
        for k, r in g.iterrows():
            img = cv2.imread(str(DATA / r["crop_path"]))
            if img is None:
                continue
            y, x = divmod(k, COLS)
            canvas[y * TILE:(y + 1) * TILE, x * TILE:(x + 1) * TILE] = cv2.resize(img, (TILE, TILE))
            cv2.putText(canvas, str(k), (x * TILE + 3, y * TILE + 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, str(k), (x * TILE + 3, y * TILE + 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 0), 1, cv2.LINE_AA)
        stem = f"{src}__{label}"
        cv2.imwrite(str(gdir / f"{stem}.png"), canvas)
        g[["crop_id", "fine", "coarse", "label_status"]].rename_axis("tile").to_csv(gdir / f"{stem}.csv")
    print(f"grids -> {gdir.relative_to(ROOT)}")


def queue_conflicts() -> pd.DataFrame:
    return pd.read_csv(CONFLICTS_CSV)[["crop_id"]].assign(reason="duplicate_group_disagrees")


def queue_predictions(df: pd.DataFrame, path: str, min_conf: float) -> pd.DataFrame:
    pred = pd.read_csv(path)
    # Compare against the *current* labels (they may have changed since the predictions were made).
    pred = pred.drop(columns=[c for c in ("coarse", "fine", "label_status", "source") if c in pred])
    pred = pred.merge(df[["crop_id", "coarse", "label_status"]], on="crop_id")
    pred = pred[pred["coarse"].notna() & (pred["pred_coarse"] != pred["coarse"]) & (pred["confidence"] >= min_conf)]
    pred = pred.sort_values("confidence", ascending=False)
    return pred[["crop_id"]].assign(reason="model_disagrees")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grids", action="store_true")
    p.add_argument("--per-grid", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--queue-conflicts", action="store_true")
    p.add_argument("--queue-predictions", metavar="CSV")
    p.add_argument("--min-conf", type=float, default=0.8)
    args = p.parse_args(argv)

    df = load_table()
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "summary.md").write_text(summary(df))
    print(f"summary -> {(REPORTS / 'summary.md').relative_to(ROOT)}")
    if args.grids:
        write_grids(df, args.per_grid, args.seed)

    queues = []
    if args.queue_conflicts:
        queues.append(queue_conflicts())
    if args.queue_predictions:
        queues.append(queue_predictions(df, args.queue_predictions, args.min_conf))
    if queues:
        q = pd.concat(queues).drop_duplicates("crop_id")
        QUEUE_CSV.parent.mkdir(parents=True, exist_ok=True)
        q.to_csv(QUEUE_CSV, index=False)
        print(f"{len(q)} crops queued -> {QUEUE_CSV.relative_to(ROOT)} "
              f"(review with: python -m data_engineering.label_tool --queue {QUEUE_CSV.relative_to(ROOT)})")


if __name__ == "__main__":
    main()
