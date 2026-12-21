"""Training data: manifest rows -> (image tensor, coarse target, fine target).

Images are the preprocessed crops written by data_engineering/crop.py
(already white-balanced and masked, with masked pixels at exactly 128).
Tensors are float in [0, 1]; ImageNet normalisation happens inside the model,
so exported models take plain [0, 1] RGB.

Augmentations target what differs between our data and a real webcam, and
never shift hue (that would turn one eye colour into another):
  * geometry: flip, small rotation / scale / shift (fill = mask grey)
  * residual white-balance error: random per-channel gains
  * exposure: brightness / contrast / mild saturation
  * image quality: blur, JPEG, and random pixelation for every class
    (light-eyed images in one source are mostly tiny upscaled ones; without
    this the model can learn "pixelated = light eyes")
Colour augmentations are applied only to iris pixels; masked pixels are reset
to 128 afterwards so the model never sees a tinted mask.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

from .labels import COARSE_CLASSES, FINE_CLASSES
from .preprocess import NEUTRAL

TRAIN_SPLITS = ("train",)
COARSE_INDEX = {c: i for i, c in enumerate(COARSE_CLASSES)}
FINE_INDEX = {c: i for i, c in enumerate(FINE_CLASSES)}
IGNORE = -1


def load_manifest(path: str | Path, splits: tuple[str, ...] | None = None,
                  require_label: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    if splits is not None:
        df = df[df["split"].isin(splits)]
    df = df[df["split"] != "excluded"]
    if require_label:
        df = df[df["coarse"].isin(COARSE_CLASSES)]
    return df.reset_index(drop=True)


def targets(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    coarse = df["coarse"].map(COARSE_INDEX).fillna(IGNORE).astype(int).to_numpy()
    fine = df["fine"].map(FINE_INDEX).fillna(IGNORE).astype(int).to_numpy()
    return coarse, fine


# ----------------------------------------------------------------------------
# Augmentation
# ----------------------------------------------------------------------------

class WhiteBalanceJitter:
    """Multiply each channel by exp(N(0, sigma)): leftover lighting colour after white balance."""

    def __init__(self, sigma: float = 0.08, p: float = 0.8):
        self.sigma, self.p = sigma, p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:  # float [0,1], (3,H,W)
        if random.random() > self.p:
            return x
        gains = torch.exp(torch.randn(3, 1, 1) * self.sigma)
        return (x * gains).clamp(0, 1)


class Pixelate:
    """Downscale to a random small size, then upscale with nearest neighbour."""

    def __init__(self, min_frac: float = 0.12, max_frac: float = 0.5, p: float = 0.3):
        self.min_frac, self.max_frac, self.p = min_frac, max_frac, p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        h, w = x.shape[-2:]
        f = random.uniform(self.min_frac, self.max_frac)
        small = F.resize(x, [max(6, int(h * f)), max(6, int(w * f))], antialias=True)
        return F.resize(small, [h, w], interpolation=v2.InterpolationMode.NEAREST)


class RandomJPEG:
    def __init__(self, quality: tuple[int, int] = (30, 90), p: float = 0.3):
        self.t, self.p = v2.JPEG(quality), p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:  # uint8
        return self.t(x) if random.random() < self.p else x


class EyeTransform:
    """uint8 (3,S,S) crop -> float [0,1] (3,size,size)."""

    def __init__(self, size: int, train: bool):
        self.size, self.train = size, train
        self.geometric = v2.Compose([
            v2.RandomHorizontalFlip(),
            v2.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=NEUTRAL),
        ])
        self.jpeg = RandomJPEG()
        self.colour = v2.Compose([
            WhiteBalanceJitter(),
            v2.ColorJitter(brightness=0.25, contrast=0.2, saturation=0.15, hue=0),
            v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
            Pixelate(),
        ])

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        img = F.resize(img, [self.size, self.size], antialias=True)
        if not self.train:
            return img.float() / 255
        img = self.geometric(img)
        mask = (img == NEUTRAL).all(0)          # masked-out pixels (after the geometry moved them)
        img = self.jpeg(img)
        x = self.colour(img.float() / 255)
        x[:, mask] = NEUTRAL / 255               # the mask stays exactly neutral grey
        return x


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------

class EyeDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_root: str | Path, size: int, train: bool):
        self.df = df.reset_index(drop=True)
        self.root = Path(data_root)
        self.transform = EyeTransform(size, train)
        self.coarse, self.fine = targets(self.df)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        with Image.open(self.root / self.df.at[i, "crop_path"]) as im:
            arr = np.array(im.convert("RGB"))  # copy: PIL arrays are read-only
        x = self.transform(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
        return x, int(self.coarse[i]), int(self.fine[i]), i


def balanced_sampler(df: pd.DataFrame, seed: int = 0) -> WeightedRandomSampler:
    """Oversample rare classes, gently: weight = 1 / sqrt(count of the row's class).

    Buckets are fine classes, plus one per coarse class for coarse-only rows.
    Square root rather than full balancing, so a class with a few dozen
    examples isn't repeated until the model memorises it.
    """
    bucket = df["fine"].fillna("coarse:" + df["coarse"].astype(str))
    weights = 1.0 / np.sqrt(bucket.map(bucket.value_counts()).to_numpy(dtype=np.float64))
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(weights), num_samples=len(df), replacement=True, generator=g)
