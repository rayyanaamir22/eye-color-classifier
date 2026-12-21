import numpy as np
import pandas as pd
import pytest

from data_engineering.build_manifest import apply_overrides, assign_splits
from data_engineering.common import parse_roboflow_url
from data_engineering.dedupe import group_hashes


def _toy_manifest(n_groups=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        coarse = rng.choice(["dark", "intermediate", "light"])
        src = "held" if g % 20 == 0 else "a"
        for k in range(rng.integers(1, 4)):
            rows.append({"crop_id": f"{g}_{k}", "group_id": f"g{g}", "source": src if k == 0 else "a",
                         "coarse": coarse})
    return pd.DataFrame(rows)


def test_groups_never_span_splits():
    df = _toy_manifest()
    df["split"] = assign_splits(df, {"held": "ood_test"})
    assert df.groupby("group_id")["split"].nunique().max() == 1
    assert df["split"].notna().all()


def test_fixed_source_pulls_whole_group():
    df = _toy_manifest()
    df["split"] = assign_splits(df, {"held": "ood_test"})
    held_groups = set(df.loc[df["source"] == "held", "group_id"])
    assert (df.loc[df["group_id"].isin(held_groups), "split"] == "ood_test").all()


def test_split_fractions_roughly_80_10_10():
    df = _toy_manifest(2000)
    split = assign_splits(df, {})
    frac = split.value_counts(normalize=True)
    assert abs(frac["train"] - 0.8) < 0.03 and abs(frac["val"] - 0.1) < 0.03 and abs(frac["test"] - 0.1) < 0.03


def test_overrides_replace_labels():
    df = pd.DataFrame({"crop_id": ["a", "b"], "fine": ["blue", "brown"], "coarse": ["light", "dark"],
                       "label_status": ["source", "source"]})
    ov = pd.DataFrame({"crop_id": ["b"], "fine": [None], "coarse": ["intermediate"],
                       "label_status": ["coarse_only"], "labeller": ["human"], "timestamp": ["t"]})
    out = apply_overrides(df, ov).set_index("crop_id")
    assert out.loc["a", "fine"] == "blue"
    assert pd.isna(out.loc["b", "fine"]) and out.loc["b", "coarse"] == "intermediate"


def test_group_hashes_matches_near_and_mirrored_duplicates():
    base = np.uint64(0x0F0F_0F0F_0F0F_0F0F)
    near = base ^ np.uint64(0b111)                      # 3 bits differ
    far = np.uint64(0xFFFF_0000_FFFF_0000)
    h = np.array([base, near, far, np.uint64(0x1234)], np.uint64)
    hm = np.array([np.uint64(0x1234), np.uint64(1), np.uint64(2), base], np.uint64)  # image 3 is a mirror of image 0
    roots = group_hashes(h, hm, threshold=8)
    assert roots[0] == roots[1] == roots[3]
    assert roots[2] != roots[0]


@pytest.mark.parametrize("url,expected", [
    ("https://universe.roboflow.com/fashion-by4cb/eye-color-bc6ji/dataset/4", ("fashion-by4cb", "eye-color-bc6ji", 4)),
    ("https://universe.roboflow.com/ws/proj", ("ws", "proj", None)),
    ("https://universe.roboflow.com/ws/proj/model/2?x=1", ("ws", "proj", 2)),
])
def test_parse_roboflow_url(url, expected):
    assert parse_roboflow_url(url) == expected


def test_chroma_keeps_same_shape_different_colour_apart():
    h = np.array([5, 5, 5], np.uint64)          # identical structure
    chroma = np.array([[0, -20], [1, -19], [15, 25]], np.float32)  # blue, blue, brown
    roots = group_hashes(h, h, threshold=8, chroma=chroma)
    assert roots[0] == roots[1] and roots[2] != roots[0]
