"""DermaMNIST (MedMNIST v3, 64x64): HAM10000 dermatoscope images in 7 classes, with official train/val/test splits.

Images stay in memory as uint8 tensors; augmentation runs on whole batches with one affine grid_sample call,
which is far faster on a CPU than per-image PIL transforms.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CLASSES = ["AK", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
CLASS_NAMES = {"AK": "Actinic keratosis", "BCC": "Basal cell carcinoma", "BKL": "Benign keratosis",
               "DF": "Dermatofibroma", "MEL": "Melanoma", "NV": "Melanocytic nevus", "VASC": "Vascular lesion"}
URL = "https://zenodo.org/records/10519652/files/dermamnist_64.npz?download=1"
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "dermamnist_64.npz"


@dataclass
class Split:
    x: torch.Tensor  # uint8 (N,3,H,W)
    y: torch.Tensor  # int64 (N,)


@dataclass
class Derma:
    train: Split
    val: Split
    test: Split
    mean: torch.Tensor
    std: torch.Tensor

    def counts(self) -> np.ndarray:
        return np.bincount(self.train.y.numpy(), minlength=len(CLASSES))

    def normalize(self, x_uint8: torch.Tensor) -> torch.Tensor:
        return (x_uint8.float() / 255.0 - self.mean[:, None, None]) / self.std[:, None, None]


def load(path: str | Path = DEFAULT_PATH, size: int = 32, limit: int | None = None) -> Derma:
    """size: 64 keeps the stored resolution; 32 averages 2x2 pixel blocks (4x less compute, fits a laptop CPU)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download it from {URL}")
    d = np.load(path)

    def split(name):
        x = torch.from_numpy(d[f"{name}_images"]).permute(0, 3, 1, 2).contiguous()
        y = torch.from_numpy(d[f"{name}_labels"].ravel().astype(np.int64))
        if size != x.shape[-1]:
            x = F.interpolate(x.float(), size=(size, size), mode="area").round().clamp(0, 255).to(torch.uint8)
        if limit:
            x, y = x[:limit], y[:limit]
        return Split(x, y)

    tr, va, te = split("train"), split("val"), split("test")
    xf = tr.x.float() / 255.0
    return Derma(tr, va, te, xf.mean((0, 2, 3)), xf.std((0, 2, 3)))


def load_display(path: str | Path = DEFAULT_PATH, split: str = "test") -> tuple[np.ndarray, np.ndarray]:
    """Full 64 px images (N,64,64,3 uint8) and labels, for showing in the app."""
    d = np.load(Path(path))
    return d[f"{split}_images"], d[f"{split}_labels"].ravel().astype(np.int64)


def augment(x: torch.Tensor, level: str, gen: torch.Generator | None = None) -> torch.Tensor:
    """x: normalised float batch. level: none | flip | strong."""
    if level == "none":
        return x
    n = x.shape[0]
    r = lambda *s: torch.rand(*s, generator=gen)  # noqa: E731
    sx = torch.where(r(n) < 0.5, -1.0, 1.0)
    sy = torch.where(r(n) < 0.5, -1.0, 1.0)
    if level == "flip":
        theta = torch.zeros(n, 2, 3)
        theta[:, 0, 0], theta[:, 1, 1] = sx, sy
    elif level == "strong":
        ang = r(n) * 2 * math.pi
        scale = 0.8 + 0.4 * r(n)       # zoom in/out by up to 20 %
        tx, ty = (r(n) - 0.5) * 0.2, (r(n) - 0.5) * 0.2
        c, s = torch.cos(ang) / scale, torch.sin(ang) / scale
        theta = torch.stack([torch.stack([c * sx, -s, tx], 1), torch.stack([s * sy, c, ty], 1)], 1)
    else:
        raise ValueError(level)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    if level == "strong":  # brightness / contrast jitter in normalised space
        b = (r(n, 1, 1, 1) - 0.5) * 0.4
        k = 0.8 + 0.4 * r(n, 1, 1, 1)
        m = out.mean((1, 2, 3), keepdim=True)
        out = (out - m) * k + m + b
    return out
