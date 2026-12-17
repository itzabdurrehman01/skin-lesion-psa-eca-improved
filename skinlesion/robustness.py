"""Robustness of a trained model to realistic image variations (evidence for limitation L3)."""
from __future__ import annotations

import io
import zlib

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader

from .data import ISICDataset, eval_transform
from .engine import predict
from .metrics import compute_metrics


def _noise(sigma):
    def f(im):
        a = np.asarray(im, dtype=np.float32)
        rng = np.random.default_rng(zlib.crc32(im.tobytes()[:4096]))
        return Image.fromarray(np.clip(a + rng.normal(0, sigma, a.shape), 0, 255).astype(np.uint8))
    return f


def _jpeg(q):
    def f(im):
        b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0)
        return Image.open(b).convert("RGB")
    return f


PERTURBATIONS = {
    "clean": None,
    "rotate 90": lambda im: im.rotate(90, expand=True),
    "rotate 180": lambda im: im.rotate(180),
    "vertical flip": lambda im: im.transpose(Image.FLIP_TOP_BOTTOM),
    "darker (x0.6)": lambda im: ImageEnhance.Brightness(im).enhance(0.6),
    "brighter (x1.4)": lambda im: ImageEnhance.Brightness(im).enhance(1.4),
    "low contrast (x0.6)": lambda im: ImageEnhance.Contrast(im).enhance(0.6),
    "gaussian noise (s=15)": _noise(15),
    "blur (r=2)": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
    "JPEG q=20": _jpeg(20),
}


def robustness_report(model, cfg, test_df, device, amp=True, perturbations=PERTURBATIONS, log=print) -> dict:
    out = {}
    for name, fn in perturbations.items():
        ds = ISICDataset(test_df, eval_transform(cfg), pre_tf=fn)
        dl = DataLoader(ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
        y, p, _ = predict(model, dl, device, amp)
        m = compute_metrics(y, p)
        out[name] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "balanced_accuracy": m["balanced_accuracy"]}
        log(f"  {name:22s} acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}")
    clean = out["clean"]["macro_f1"]
    for v in out.values():
        v["macro_f1_drop"] = clean - v["macro_f1"]
    return out
