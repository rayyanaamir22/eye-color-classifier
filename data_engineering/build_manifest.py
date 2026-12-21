"""Step 5: merge crops + duplicate groups + human labels into the training manifest.

    python -m data_engineering.build_manifest [--seed 0]

Writes data/processed/manifest.csv with one row per crop and a ``split``:
  train / val / test   80/10/10 by duplicate group, stratified by coarse label
  ood_test             every crop from a source with ``holdout: true``
  <custom>             every crop from a source with ``split: <name>`` (e.g. webcam_test)
  excluded             rejected by a human, or unusable crop (eye closed, tiny, hidden)

A whole duplicate group always lands in one split. If any member of a group
comes from a held-out or fixed-split source, the whole group goes there, so
no copy of a test image is trained on.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from eyecolor.labels import STATUS_REJECTED

from .common import CROPS_CSV, GROUPS_CSV, MANIFEST_CSV, OVERRIDES_CSV, ROOT, load_sources

SPLIT_FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}
OVERRIDE_COLUMNS = ["crop_id", "fine", "coarse", "label_status", "labeller", "timestamp"]


def load_overrides() -> pd.DataFrame:
    if not OVERRIDES_CSV.exists():
        return pd.DataFrame(columns=OVERRIDE_COLUMNS)
    ov = pd.read_csv(OVERRIDES_CSV)
    return ov.sort_values("timestamp").drop_duplicates("crop_id", keep="last")


def apply_overrides(df: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    """Replace fine/coarse/label_status with the latest human decision per crop."""
    df = df.copy()
    df["labeller"] = None
    if overrides.empty:
        return df
    ov = overrides.set_index("crop_id")
    hit = df["crop_id"].isin(ov.index)
    for col in ("fine", "coarse", "label_status", "labeller"):
        df.loc[hit, col] = df.loc[hit, "crop_id"].map(ov[col])
    return df


def assign_splits(df: pd.DataFrame, fixed: dict[str, str], seed: int = 0,
                  fractions: dict[str, float] = SPLIT_FRACTIONS) -> pd.Series:
    """Return a split name per row; every group_id gets exactly one split."""
    group_split: dict[str, str] = {}
    for gid, sources in df.groupby("group_id")["source"]:
        hits = sorted({fixed[s] for s in sources if s in fixed})
        if hits:
            group_split[gid] = hits[0]

    free = df[~df["group_id"].isin(group_split)]
    sizes = free.groupby("group_id").size()
    majority = free.groupby("group_id")["coarse"].agg(
        lambda s: s.mode().iloc[0] if s.notna().any() else "_unlabelled")
    rng = np.random.default_rng(seed)
    names = list(fractions)
    for _, gids in majority.groupby(majority):
        gids = list(gids.index)
        rng.shuffle(gids)
        filled = dict.fromkeys(names, 0)
        total = int(sizes[gids].sum())
        for gid in gids:
            # Give the group to the split that is furthest below its target share.
            split = max(names, key=lambda n: fractions[n] * total - filled[n])
            group_split[gid] = split
            filled[split] += int(sizes[gid])
    return df["group_id"].map(group_split)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    crops = pd.read_csv(CROPS_CSV)
    groups = pd.read_csv(GROUPS_CSV)
    df = crops.merge(groups, on="raw_path", how="left")
    missing = df["group_id"].isna()
    if missing.any():
        raise SystemExit(f"{int(missing.sum())} crops have no group; rerun dedupe")

    df = apply_overrides(df, load_overrides())

    fixed = {}
    for s in load_sources():
        if s.get("split"):
            fixed[s["name"]] = s["split"]
        elif s.get("holdout"):
            fixed[s["name"]] = "ood_test"
    df = df[df["source"].isin([s["name"] for s in load_sources()])]

    df["split"] = assign_splits(df, fixed, args.seed)
    excluded = (df["label_status"] == STATUS_REJECTED) | ~df["usable"].astype(bool)
    df.loc[excluded, "split"] = "excluded"

    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST_CSV, index=False)
    print(f"manifest: {len(df)} crops -> {MANIFEST_CSV.relative_to(ROOT)}")
    print(pd.crosstab(df["split"], df["coarse"].fillna("(none)"), margins=True).to_string())


if __name__ == "__main__":
    main()
