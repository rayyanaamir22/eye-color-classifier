import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from eyecolor.data import IGNORE, EyeTransform, balanced_sampler, targets  # noqa: E402
from eyecolor.evaluate import confusion, ece, macro_f1  # noqa: E402
from eyecolor.model import EyeColorNet  # noqa: E402
from eyecolor.preprocess import NEUTRAL  # noqa: E402
from eyecolor.train import assign_folds  # noqa: E402


def _crop(size=96):
    """A blue ring on the neutral mask grey, like a real preprocessed crop."""
    img = torch.full((3, size, size), NEUTRAL, dtype=torch.uint8)
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    d = ((xx - size / 2) ** 2 + (yy - size / 2) ** 2).sqrt()
    ring = (d > size * 0.12) & (d < size * 0.4)
    img[:, ring] = torch.tensor([60, 100, 170], dtype=torch.uint8)[:, None]
    return img


def test_augmentation_keeps_mask_exactly_grey():
    torch.manual_seed(0)
    t = EyeTransform(64, train=True)
    for _ in range(20):
        x = t(_crop())
        assert x.shape == (3, 64, 64) and x.dtype == torch.float32
        assert 0 <= x.min() and x.max() <= 1
        corner = x[:, :4, :4]  # always outside the ring
        assert torch.allclose(corner, torch.full_like(corner, NEUTRAL / 255))


def test_eval_transform_is_deterministic():
    t = EyeTransform(64, train=False)
    assert torch.equal(t(_crop()), t(_crop()))


def test_tiny_model_interface():
    m = EyeColorNet("tiny_cnn", pretrained=False).eval()
    c, f = m(torch.rand(2, 3, 64, 64))
    assert c.shape == (2, 3) and f.shape == (2, 6)


def test_targets_mark_missing_fine_as_ignore():
    df = pd.DataFrame({"coarse": ["light", "intermediate"], "fine": ["blue", None]})
    yc, yf = targets(df)
    assert yc.tolist() == [2, 1] and yf.tolist() == [1, IGNORE]


def test_metrics():
    y = np.array([0, 0, 1, 1, IGNORE])
    p = np.array([0, 1, 1, 1, 0])
    cm = confusion(y, p, 3)
    assert cm.sum() == 4 and cm[0, 1] == 1
    assert macro_f1(cm) == pytest.approx((2 / 3 + 0.8) / 2)  # class 2 absent: not averaged
    probs = np.eye(3)[[0, 1, 1, 1]]
    assert ece(probs, y[:4]) == pytest.approx(0.25)  # 100% confident, 75% right


def test_folds_keep_groups_together():
    df = pd.DataFrame({"group_id": [f"g{i // 3}" for i in range(300)]})
    folds = assign_folds(df, 5)
    assert pd.Series(folds).groupby(df["group_id"]).nunique().max() == 1
    assert set(folds) == set(range(5))


def test_balanced_sampler_upweights_rare_class():
    df = pd.DataFrame({"fine": ["blue"] * 90 + ["amber"] * 10, "coarse": ["light"] * 90 + ["intermediate"] * 10})
    w = balanced_sampler(df).weights
    assert w[-1] / w[0] == pytest.approx(3.0)  # sqrt(90 / 10)
