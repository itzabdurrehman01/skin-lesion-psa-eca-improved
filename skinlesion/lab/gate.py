"""The gatekeeper: a small CNN that answers "is this a close-up of a skin lesion at all?" before any diagnosis is shown.

A classifier's probabilities always add up to 100 %, so on a poster it still names a lesion, often with full confidence.
The gate was trained on lesions against posters, documents, charts, screens and photos (scripts/train_gate.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .models import SimpleCNN

WIDTH = 16


def tiny(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB").resize((64, 64), Image.BICUBIC))


def build() -> SimpleCNN:
    return SimpleCNN(2, dropout=0.2, width=WIDTH)


def prepare(x_uint8: torch.Tensor) -> torch.Tensor:
    return (x_uint8.float() / 255 - 0.5) / 0.25


class Gate:
    def __init__(self, lab: Path):
        d = Path(lab) / "gate"
        self.meta = json.load(open(d / "gate.json"))
        self.model = build()
        self.model.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        self.model.eval()

    @torch.no_grad()
    def score(self, im: Image.Image) -> float:
        """Probability of 'skin lesion': the lower of the whole picture and its central 4:3 part, averaged over 4 quarter turns."""
        from .diagnose import frame
        x = torch.from_numpy(np.stack([tiny(im), tiny(frame(im))])).permute(0, 3, 1, 2)
        x = prepare(torch.cat([torch.rot90(x, k, (2, 3)) for k in range(4)]))
        return float(self.model(x).softmax(1)[:, 1].view(4, 2).mean(0).min())

    def is_lesion(self, im: Image.Image) -> bool:
        return self.score(im) >= self.meta["threshold"]


def available(lab: Path) -> bool:
    d = Path(lab) / "gate"
    return (d / "gate.json").exists() and (d / "model.pt").exists()
