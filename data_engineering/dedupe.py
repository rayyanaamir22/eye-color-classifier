"""Step 3: group near-duplicate images so splits can't leak.

    python -m data_engineering.dedupe [--threshold 8]

Roboflow exports often contain augmented copies of the same photo (flipped,
brightened, slightly cropped), and different datasets re-upload the same
images. If one copy lands in train and another in test, test accuracy is a
lie, which is probably part of why v0 looked better than it was.

Every raw image gets a 64-bit perceptual hash of itself and of its mirror
image, plus its average chroma (LAB a*, b*; unaffected by brightness edits).
Two images are duplicates when their hashes differ in at most ``threshold``
bits AND their chroma is within ``chroma_tol``. The chroma check matters
here: perceptual hashes only see grayscale structure, so a blue and a brown
eye photographed the same way would otherwise merge. Duplicates are grouped
with union-find, across all sources. Both eyes of one photo
always share a group. Writes data/interim/groups.csv (raw_path -> group_id)
and data/interim/conflicts.csv (groups whose members carry different labels:
review these first).
"""

from __future__ import annotations

import argparse

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .common import CONFLICTS_CSV, CROPS_CSV, GROUPS_CSV, ROOT


def phash64(img: Image.Image) -> int:
    return int(str(imagehash.phash(img)), 16)


def hash_image(path) -> tuple[int, int, np.ndarray]:
    """(phash, mirrored phash, mean LAB a*/b*) of one image."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        small = cv2.resize(np.asarray(im), (32, 32), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        return phash64(im), phash64(ImageOps.mirror(im)), lab[:, 1:].mean(0)


def _popcount64(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def group_hashes(h: np.ndarray, hm: np.ndarray, threshold: int, chroma: np.ndarray | None = None,
                 chroma_tol: float = 6.0, chunk: int = 1024) -> list[int]:
    """Union images whose hash (or mirrored hash) is within ``threshold`` bits
    and, if ``chroma`` (n, 2) is given, whose mean a*/b* differ by at most ``chroma_tol``."""
    n = len(h)
    uf = UnionFind(n)
    for start in range(0, n, chunk):
        a = h[start:start + chunk, None]
        close = np.minimum(_popcount64(a ^ h[None, :]), _popcount64(a ^ hm[None, :])) <= threshold
        if chroma is not None:
            dc = np.linalg.norm(chroma[start:start + chunk, None, :] - chroma[None, :, :], axis=-1)
            close &= dc <= chroma_tol
        for i, j in zip(*np.nonzero(close)):
            if start + i < j:
                uf.union(start + i, j)
    return [uf.find(i) for i in range(n)]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threshold", type=int, default=8, help="max differing bits (of 64) to call two images duplicates")
    p.add_argument("--chroma-tol", type=float, default=6.0, help="max mean LAB a*/b* distance for duplicates")
    args = p.parse_args(argv)

    crops = pd.read_csv(CROPS_CSV)
    raws = crops.drop_duplicates("raw_path")[["raw_path", "raw_sha1", "source"]].reset_index(drop=True)
    print(f"hashing {len(raws)} raw images...")
    hashes = [hash_image(ROOT / rp) for rp in raws["raw_path"]]
    h = np.array([a for a, _, _ in hashes], dtype=np.uint64)
    hm = np.array([b for _, b, _ in hashes], dtype=np.uint64)
    chroma = np.stack([c for _, _, c in hashes])

    roots = group_hashes(h, hm, args.threshold, chroma, args.chroma_tol)  # byte-identical files have distance 0, so they group too
    root_ids = {r: k for k, r in enumerate(sorted(set(roots)))}
    raws["group_id"] = [f"g{root_ids[r]:06d}" for r in roots]
    raws[["raw_path", "group_id"]].to_csv(GROUPS_CSV, index=False)

    sizes = raws["group_id"].value_counts()
    cross = raws.groupby("group_id")["source"].nunique()
    print(f"{len(raws)} images -> {len(sizes)} groups; {int((sizes > 1).sum())} groups have duplicates "
          f"({int(sizes[sizes > 1].sum())} images); {int((cross > 1).sum())} groups span several sources")
    big = sizes[sizes > max(20, 0.02 * len(raws))]
    if len(big):
        print(f"WARNING: {len(big)} very large groups (largest {int(big.max())} images). Chained near-duplicates "
              f"can merge unrelated photos; inspect them or lower --threshold / --chroma-tol.")

    merged = crops.merge(raws[["raw_path", "group_id"]], on="raw_path")
    labelled = merged.dropna(subset=["coarse"])
    n_labels = labelled.groupby("group_id")["coarse"].nunique()
    conflict_groups = n_labels[n_labels > 1].index
    conflicts = labelled[labelled["group_id"].isin(conflict_groups)].sort_values("group_id")
    conflicts[["group_id", "crop_id", "source", "raw_label", "fine", "coarse"]].to_csv(CONFLICTS_CSV, index=False)
    print(f"{len(conflict_groups)} duplicate groups disagree on the coarse label -> {CONFLICTS_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
