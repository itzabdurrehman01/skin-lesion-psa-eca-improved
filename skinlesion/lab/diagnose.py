"""Analyse one uploaded photo: two calibrated CNNs averaged over 8 orientations, an "is this a skin lesion?" check (gate.py),
a malignancy alert level and the most similar training images.

scripts/build_analyser.py fits everything that is not a network weight on the training/validation sets and writes
results_lab/analyser/{analyser.json, reference.npz}. The test set is only used there to report the final scores.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError

from .data import CLASSES
from . import gate as G
from .introspect import gradcam, saliency
from .train import load_run

MEMBERS = ("main_ce", "main_focal")
MALIGNANT = ("AK", "BCC", "MEL")
MAX_PIXELS = 60_000_000
MIN_SIDE = 32


class BadImage(ValueError):
    """The upload cannot be analysed; the message is written for the person who uploaded it."""


def open_image(raw: bytes) -> Image.Image:
    """Decode an upload safely: honours phone rotation (EXIF), flattens transparency, refuses broken, tiny or huge files."""
    if not raw:
        raise BadImage("This file is empty. Choose another image.")
    try:
        im = Image.open(io.BytesIO(raw))
        if im.width * im.height > MAX_PIXELS:
            raise BadImage(f"This image is {im.width} × {im.height} pixels, which is too large. Resize it below 60 megapixels.")
        im.load()
        im = ImageOps.exif_transpose(im)
    except BadImage:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise BadImage("This file could not be read as an image. It may be damaged, or not really a JPG or PNG.") from None
    if min(im.size) < MIN_SIDE:
        raise BadImage(f"This image is only {im.width} × {im.height} pixels. Use one that is at least {MIN_SIDE} pixels on each side.")
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        rgba = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
    elif im.mode.startswith("I;16") or im.mode in ("I", "F"):   # 16-bit greyscale: rescale instead of clipping
        a = np.asarray(im, dtype=np.float32)
        im = Image.fromarray(((a - a.min()) / max(float(np.ptp(a)), 1e-6) * 255).astype(np.uint8))
    return im.convert("RGB")


def frame(im: Image.Image, aspect: float = 4 / 3) -> Image.Image:
    """The part of the photo that is analysed. HAM10000 photos are 4:3, so only longer or taller images are centre-cropped."""
    w, h = im.size
    if w > h * aspect:
        nw = round(h * aspect)
        return im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    if h > w * aspect:
        nh = round(w * aspect)
        return im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return im


def to_uint8(im: Image.Image, size: int) -> torch.Tensor:
    """Squeeze to a square exactly as MedMNIST did, via 64 px, then to the model's input size. Returns (1,3,size,size)."""
    a = np.array(im.convert("RGB").resize((64, 64), Image.BICUBIC))
    x = torch.from_numpy(a).permute(2, 0, 1)[None]
    if size != 64:
        x = F.interpolate(x.float(), size=(size, size), mode="area").round().clamp(0, 255).to(torch.uint8)
    return x


def eight_views(x: torch.Tensor) -> torch.Tensor:
    """The 8 flips and quarter turns of a batch, stacked: (8*N,3,H,W). A lesion has no 'up', so all are equally valid."""
    r = [torch.rot90(x, k, (2, 3)) for k in range(4)]
    return torch.cat(r + [v.flip(3) for v in r])


@torch.no_grad()
def tta_logits_embed(model, x_norm: torch.Tensor, bs: int = 32):
    """Per-view logits (8,N,C) and view-averaged embedding (N,D). Views are built chunk by chunk to stay within a laptop's memory."""
    model.eval()
    lo, em = [], []
    for i in range(0, len(x_norm), bs):
        x = x_norm[i:i + bs]
        f = model.features(eight_views(x))
        lo.append(model.head(f).view(8, len(x), -1))
        em.append(f.mean((2, 3)).view(8, len(x), -1).mean(0))
    return torch.cat(lo, 1), torch.cat(em)


def combine(logits: list[torch.Tensor], temps, weights) -> torch.Tensor:
    """Weighted mean of the members' temperature-scaled, view-averaged probabilities: (N,C)."""
    return sum(w * F.softmax(lo / t, -1).mean(0) for lo, t, w in zip(logits, temps, weights))


@dataclass
class Result:
    probs: np.ndarray
    member_probs: dict
    pred: int
    malignant: float
    alert: bool
    distance: float
    unfamiliar: bool
    skin: float
    agreement: float
    view: Image.Image
    cam: np.ndarray
    saliency: np.ndarray
    neighbours: list = field(default_factory=list)

    @property
    def code(self):
        return CLASSES[self.pred]

    @property
    def confidence(self):
        return float(self.probs[self.pred])


class Analyser:
    def __init__(self, lab: Path):
        d = Path(lab) / "analyser"
        self.meta = json.load(open(d / "analyser.json"))
        ref = np.load(d / "reference.npz")
        self.mu, self.prec = ref["mu"], ref["prec"]
        self.ref_z, self.ref_y = ref["z"].astype(np.float32), ref["y"]
        self.gate = G.Gate(lab) if G.available(lab) else None
        self.members = {}
        for n in self.meta["members"]:
            m, spec, ck = load_run(Path(lab) / n)
            self.members[n] = (m, spec, ck["mean"][:, None, None], ck["std"][:, None, None])

    def _norm(self, n, x8):
        _, _, mean, std = self.members[n]
        return (x8.float() / 255 - mean) / std

    def distance(self, z: np.ndarray) -> np.ndarray:
        d = z - self.mu
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, self.prec, d), 0))

    def analyse(self, im: Image.Image, k: int = 6) -> Result:
        meta, view = self.meta, frame(im)
        logits, embeds, single = [], [], {}
        for n, (m, spec, _, _) in self.members.items():
            lo, em = tta_logits_embed(m, self._norm(n, to_uint8(view, spec.size)))
            logits.append(lo)
            embeds.append(em.numpy())
        for n, lo, t in zip(self.members, logits, meta["temperatures"]):
            single[n] = F.softmax(lo / t, -1).mean(0)[0].numpy()
        p = combine(logits, meta["temperatures"], meta["weights"])[0].numpy()
        pred = int(p.argmax())
        views = combine_views(logits, meta["temperatures"], meta["weights"])
        z = np.concatenate(embeds, 1)
        dist = float(self.distance(z)[0])
        cams, sals = [], []
        for n, w in zip(self.members, meta["weights"]):
            m, spec, _, _ = self.members[n]
            x = self._norm(n, to_uint8(view, spec.size))
            cams.append(w * gradcam(m, x, pred)[0])
            sals.append(w * saliency(m, x, pred, n=12))
        cam, sal = sum(cams), sum(sals)
        q = z[0] / np.linalg.norm(z[0])
        sim = self.ref_z @ q
        top = np.argsort(sim)[::-1][:k]
        mal = float(sum(p[CLASSES.index(c)] for c in MALIGNANT))
        skin = self.gate.score(im) if self.gate else 1.0
        odd = dist > meta["distance_limit"] or (self.gate is not None and skin < self.gate.meta["threshold"])
        return Result(p, single, pred, mal, mal >= meta["alert_level"], dist, odd, skin,
                      float((views.argmax(1) == pred).mean()), view, cam / max(cam.max(), 1e-8), sal / max(sal.max(), 1e-8),
                      [(int(i), CLASSES[int(self.ref_y[i])], float(sim[i])) for i in top])


def combine_views(logits, temps, weights) -> np.ndarray:
    """Probabilities per orientation for one image (8,C): shows how stable the answer is when the photo is turned."""
    return sum(w * F.softmax(lo[:, 0] / t, -1) for lo, t, w in zip(logits, temps, weights)).numpy()


def available(lab: Path) -> bool:
    d = Path(lab)
    return (d / "analyser" / "analyser.json").exists() and (d / "analyser" / "reference.npz").exists()
