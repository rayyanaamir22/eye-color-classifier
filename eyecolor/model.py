"""Two-head eye-colour classifier.

Every tier has the same interface, so inference code never cares which one it runs:
  input   float RGB in [0, 1], shape (N, 3, size, size)
  output  (coarse_logits (N, 3), fine_logits (N, 6))
ImageNet normalisation is a fixed layer inside the model, so the exported ONNX
file and the browser feed it plain [0, 1] pixels.
"""

from __future__ import annotations

import torch
from torch import nn

from .labels import COARSE_CLASSES, FINE_CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class TinyCNN(nn.Module):
    """~60k parameters. Mostly learns colour statistics of the iris ring."""

    def __init__(self):
        super().__init__()

        def block(cin, cout, stride):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

        self.features = nn.Sequential(block(3, 16, 2), block(16, 32, 2), block(32, 64, 2),
                                      block(64, 64, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.num_features = 64

    def forward(self, x):
        return self.features(x)


class EyeColorNet(nn.Module):
    def __init__(self, arch: str, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        if arch == "tiny_cnn":
            self.backbone = TinyCNN()
        else:
            import timm
            self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0)
        # Measure the feature size: timm's num_features can be the size *before* a
        # final head layer (e.g. MobileNetV3: 576 reported, 1024 actually returned).
        with torch.no_grad():
            was_training = self.backbone.training
            self.backbone.eval()
            n = self.backbone(torch.zeros(1, 3, 64, 64)).shape[1]
            self.backbone.train(was_training)
        self.dropout = nn.Dropout(dropout)
        self.coarse_head = nn.Linear(n, len(COARSE_CLASSES))
        self.fine_head = nn.Linear(n, len(FINE_CLASSES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.dropout(self.backbone((x - self.mean) / self.std))
        return self.coarse_head(f), self.fine_head(f)


def build_model(cfg: dict) -> EyeColorNet:
    m = cfg["model"]
    return EyeColorNet(m["arch"], m.get("pretrained", True), m.get("dropout", 0.2))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
