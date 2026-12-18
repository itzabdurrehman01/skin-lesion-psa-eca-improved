"""Look inside a trained network: layer table, filters, feature maps, Grad-CAM, saliency, embeddings, adversarial examples."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def layer_table(model: nn.Module, size: int = 32) -> list[dict]:
    """Every leaf layer with its output shape and parameter count, found by running one dummy image through hooks."""
    rows, hooks = [], []
    for name, m in model.named_modules():
        if len(list(m.children())) == 0 and name:
            def hook(mod, inp, out, name=name):
                shape = tuple(out.shape[1:]) if torch.is_tensor(out) else ()
                rows.append({"layer": name, "type": type(mod).__name__, "output": " x ".join(map(str, shape)),
                             "params": sum(p.numel() for p in mod.parameters(recurse=False))})
            hooks.append(m.register_forward_hook(hook))
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    model.train(was)
    for h in hooks:
        h.remove()
    return rows


def first_conv_filters(model: nn.Module) -> np.ndarray | None:
    """First-layer kernels as RGB images (N,k,k,3), each scaled to [0,1]."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.in_channels == 3:
            w = m.weight.detach().permute(0, 2, 3, 1).numpy()
            lo, hi = w.min((1, 2, 3), keepdims=True), w.max((1, 2, 3), keepdims=True)
            return (w - lo) / np.maximum(hi - lo, 1e-8)
    return None


def linear_templates(model: nn.Module, size: int = 32) -> np.ndarray | None:
    """For softmax regression: each class's weight vector reshaped to an image (what the class 'looks like')."""
    fc = getattr(model, "fc", None)
    if fc is None or fc.in_features != 3 * size * size:
        return None
    w = fc.weight.detach().view(-1, 3, size, size).permute(0, 2, 3, 1).numpy()
    lo, hi = w.min((1, 2, 3), keepdims=True), w.max((1, 2, 3), keepdims=True)
    return (w - lo) / np.maximum(hi - lo, 1e-8)


def conv_layers(model: nn.Module) -> list[str]:
    return [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d) and m.groups == 1]


def feature_maps(model: nn.Module, x: torch.Tensor, layer: str) -> np.ndarray:
    """Activations (C,H,W) of one layer for one normalised image x (1,3,H,W), taken after the layer's ReLU when the
    next module is one."""
    mods = dict(model.named_modules())
    store = {}
    h = mods[layer].register_forward_hook(lambda m, i, o: store.__setitem__("a", o.detach()))
    with torch.no_grad():
        model.eval()(x)
    h.remove()
    return F.relu(store["a"][0]).numpy()


def gradcam(model: nn.Module, x: torch.Tensor, cls: int | None = None):
    """Grad-CAM on the last feature map. Returns (cam HxW in [0,1] at input size, probs, class)."""
    model.eval()
    f = model.features(x).detach().requires_grad_(True)
    logits = model.head(f)
    probs = F.softmax(logits, 1)[0].detach().numpy()
    cls = int(probs.argmax()) if cls is None else cls
    g, = torch.autograd.grad(logits[0, cls], f)
    cam = F.relu((g.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach()
    cam = (cam - cam.min()) / (cam.max() - cam.min()).clamp_min(1e-8)
    return cam.numpy(), probs, cls


def saliency(model: nn.Module, x: torch.Tensor, cls: int | None = None, n: int = 24, sigma: float = 0.15, seed: int = 0):
    """SmoothGrad saliency (Smilkov et al. 2017): the input gradient of the class score (Simonyan et al. 2014),
    averaged over noisy copies of the image so strided-convolution checkerboard noise cancels out."""
    model.eval()
    if cls is None:
        with torch.no_grad():
            cls = int(model(x).argmax())
    g = torch.Generator().manual_seed(seed)
    xs = (x.repeat(n, 1, 1, 1) + sigma * torch.randn(n, *x.shape[1:], generator=g)).requires_grad_(True)
    grad, = torch.autograd.grad(model(xs)[:, cls].sum(), xs)
    s = grad.abs().mean(0).amax(0)
    s = s / s.max().clamp_min(1e-8)
    return s.numpy()


@torch.no_grad()
def embeddings(model: nn.Module, x_norm: torch.Tensor, bs: int = 256) -> np.ndarray:
    model.eval()
    return torch.cat([model.embed(x_norm[i:i + bs]) for i in range(0, len(x_norm), bs)]).numpy()


def pca2(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2-D principal component projection and the variance ratio of the two components."""
    z = z - z.mean(0)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    var = s ** 2 / max((s ** 2).sum(), 1e-12)
    return u[:, :2] * s[:2], var[:2]


def fgsm(model: nn.Module, x01: torch.Tensor, y: int, eps: float, mean, std):
    """One fast-gradient-sign step in pixel space ([0,1]). Returns the adversarial image and the perturbation."""
    norm = lambda z: (z - mean[:, None, None]) / std[:, None, None]  # noqa: E731
    model.eval()
    x = x01.clone().requires_grad_(True)
    loss = F.cross_entropy(model(norm(x)), torch.tensor([y]))
    g, = torch.autograd.grad(loss, x)
    adv = (x + eps * g.sign()).clamp(0, 1).detach()
    with torch.no_grad():
        p = F.softmax(model(norm(adv)), 1)[0].numpy()
    return adv, (adv - x01).detach(), p
