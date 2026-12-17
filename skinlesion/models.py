"""PSA-ECA network of Liu et al. (2025), rebuilt in Assignment 2 (identical layer definitions).

The only architectural addition for the improved model is an optional dropout before the classifier
(dropout=0 gives exactly the Assignment-2 network). `load_imagenet_weights` performs partial transfer
learning: every tensor whose name and shape match torchvision's ResNet-50 is copied.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ECA(nn.Module):
    """Efficient channel attention (Wang et al. 2020), kernel from Eq. 9 of Liu et al."""

    def __init__(self, c, gamma=2, b=1):
        super().__init__()
        k = int(abs(math.log2(c) / gamma + b / gamma))
        k = k if k % 2 else k + 1
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        y = x.mean((2, 3)).unsqueeze(1)
        return torch.sigmoid(self.conv(y)).squeeze(1)[:, :, None, None]


class ImprovedPSA(nn.Module):
    """Pyramid split attention with depthwise 3/5/7/9 kernels, ECA per branch, softmax across branches."""

    def __init__(self, ch, stride=1, S=4):
        super().__init__()
        assert ch % S == 0
        self.S, c = S, ch // S
        ks = [2 * (i + 1) + 1 for i in range(S)]
        self.dw = nn.ModuleList([nn.Conv2d(c, c, k, stride=stride, padding=k // 2, groups=c, bias=False) for k in ks])
        self.eca = nn.ModuleList([ECA(c) for _ in ks])

    def forward(self, x):
        feats = [dw(p) for dw, p in zip(self.dw, torch.chunk(x, self.S, 1))]
        a = F.softmax(torch.stack([e(f) for e, f in zip(self.eca, feats)], 1), dim=1)
        return torch.cat([f * a[:, i] for i, f in enumerate(feats)], 1)


class PSABottleneck(nn.Module):
    def __init__(self, cin, planes, stride=1):
        super().__init__()
        cout = planes * 4
        self.body = nn.Sequential(
            nn.Conv2d(cin, planes, 1, bias=False), nn.BatchNorm2d(planes), nn.ReLU(inplace=True),
            ImprovedPSA(planes, stride), nn.BatchNorm2d(planes), nn.ReLU(inplace=True),
            nn.Conv2d(planes, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.short = None if (stride == 1 and cin == cout) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.body(x) + (x if self.short is None else self.short(x)))


class InvertedResidualPSA(nn.Module):
    def __init__(self, cin, hidden, cout, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            ImprovedPSA(hidden, stride), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.short = None if (stride == 1 and cin == cout) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return self.body(x) + (x if self.short is None else self.short(x))


class PaperSkinNet(nn.Module):
    def __init__(self, num_classes, dropout: float = 0.0):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm2d(64),
                                  nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1))

        def stage(cin, planes, n, stride):
            return nn.Sequential(PSABottleneck(cin, planes, stride), *[PSABottleneck(planes * 4, planes) for _ in range(n - 1)])

        self.layer1, self.layer2, self.layer3 = stage(64, 64, 3, 1), stage(256, 128, 4, 2), stage(512, 256, 6, 2)
        self.layer4 = nn.Sequential(InvertedResidualPSA(1024, 2048, 512, 2), InvertedResidualPSA(512, 2048, 512),
                                    InvertedResidualPSA(512, 2048, 512))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(512, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def features(self, x):
        return self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))

    def forward(self, x):
        return self.fc(self.drop(self.pool(self.features(x)).flatten(1)))


# ------------------------------------------------------------------ transfer learning
_TV_TO_OURS = {"conv1": "body.0", "bn1": "body.1", "conv3": "body.6", "bn3": "body.7",
               "downsample.0": "short.0", "downsample.1": "short.1"}


def _map_key(k: str) -> str | None:
    if k.startswith("conv1."):
        return "stem.0." + k[len("conv1."):]
    if k.startswith("bn1."):
        return "stem.1." + k[len("bn1."):]
    parts = k.split(".")
    if parts[0] in ("layer1", "layer2", "layer3") and len(parts) >= 4:
        layer, idx, rest = parts[0], parts[1], ".".join(parts[2:])
        for src, dst in _TV_TO_OURS.items():
            if rest.startswith(src + "."):
                return f"{layer}.{idx}.{dst}.{rest[len(src) + 1:]}"
    return None  # conv2 (3x3, replaced by PSA), layer4 (replaced by inverted residuals), fc


def load_imagenet_weights(model: PaperSkinNet, state_dict: dict | None = None) -> dict:
    """Copy every ImageNet ResNet-50 tensor whose mapped name and shape match. Returns a transfer report."""
    if state_dict is None:
        from torchvision.models import ResNet50_Weights, resnet50
        state_dict = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).state_dict()
    own = model.state_dict()
    copied, skipped = [], []
    for k, v in state_dict.items():
        ok = _map_key(k)
        if ok is not None and ok in own and own[ok].shape == v.shape:
            own[ok] = v.clone()
            copied.append(ok)
        else:
            skipped.append(k)
    model.load_state_dict(own)
    n_copied = sum(own[k].numel() for k in copied if own[k].dtype.is_floating_point)
    n_total = sum(p.numel() for p in model.parameters())
    return {"tensors_copied": len(copied), "params_copied": int(n_copied), "params_total": int(n_total),
            "fraction_params_transferred": round(n_copied / n_total, 4)}


def build_model(cfg, num_classes: int = 8, load_pretrained: bool = True):
    model = PaperSkinNet(num_classes, dropout=cfg.dropout)
    report = None
    if cfg.pretrained and load_pretrained:
        report = load_imagenet_weights(model)
    return model, report


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def count_flops(model, image_size: int = 224) -> int | None:
    """Forward FLOPs for one image (multiply-add = 2 FLOPs)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        was = model.training
        model.eval()
        dev = next(model.parameters()).device
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            model(torch.zeros(1, 3, image_size, image_size, device=dev))
        model.train(was)
        return int(fc.get_total_flops())
    except Exception:
        return None
