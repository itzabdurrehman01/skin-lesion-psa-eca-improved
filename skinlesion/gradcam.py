"""Grad-CAM (Selvaraju et al., ICCV 2017) for the PSA-ECA network and inference helpers for the app."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import CLASSES, RunConfig
from .data import eval_transform
from .models import PaperSkinNet


class GradCAM:
    def __init__(self, model: PaperSkinNet, target_layer=None):
        self.model = model.eval()
        layer = target_layer if target_layer is not None else model.layer4
        self._acts = self._grads = None
        self._h1 = layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self._acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "_grads", g))

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        """x: (1,3,H,W). Returns (cam HxW in [0,1], probs (C,), class_idx)."""
        x = x.clone().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = F.softmax(logits, 1)[0].detach()
        if class_idx is None:
            class_idx = int(probs.argmax())
        logits[0, class_idx].backward()
        w = self._grads.mean((2, 3), keepdim=True)
        cam = F.relu((w * self._acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max().clamp_min(1e-8)
        return cam.detach().cpu().numpy(), probs.cpu().numpy(), class_idx

    def remove(self):
        self._h1.remove()


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45, cmap: str = "jet") -> Image.Image:
    import matplotlib
    heat = (matplotlib.colormaps[cmap](cam)[..., :3] * 255).astype(np.uint8)
    base = np.asarray(img.convert("RGB").resize(cam.shape[::-1]), dtype=np.float32)
    out = (1 - alpha) * base + alpha * heat
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def center_crop_view(img: Image.Image, cfg: RunConfig) -> Image.Image:
    """The exact region the network sees (Resize short side -> CenterCrop)."""
    from torchvision import transforms
    return transforms.Compose([transforms.Resize(cfg.resize_short), transforms.CenterCrop(cfg.image_size)])(img.convert("RGB"))


def load_checkpoint(path: str | Path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = RunConfig.from_dict(ck.get("config", {})) if ck.get("config") else RunConfig()
    model = PaperSkinNet(len(ck.get("classes", CLASSES)), dropout=cfg.dropout)
    model.load_state_dict(ck["model_state_dict"])
    model.eval().to(device)
    return model, cfg, ck


def explain(model, cfg: RunConfig, img: Image.Image, class_idx: int | None = None, device="cpu"):
    x = eval_transform(cfg)(img.convert("RGB")).unsqueeze(0).to(device)
    gc = GradCAM(model)
    try:
        cam, probs, idx = gc(x, class_idx)
    finally:
        gc.remove()
    view = center_crop_view(img, cfg)
    return {"probs": probs, "pred_idx": idx, "cam": cam, "overlay": overlay(view, cam), "view": view}
