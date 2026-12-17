"""Loss functions for class imbalance."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_weights(counts, scheme: str = "effective", beta: float = 0.999) -> torch.Tensor | None:
    """Per-class weights normalised to sum to the number of classes.

    inverse   : N / (C * n_c)
    effective : (1 - beta) / (1 - beta ** n_c)  (Cui et al., CVPR 2019, "Class-Balanced Loss")
    """
    counts = np.maximum(np.asarray(counts, dtype=np.float64), 1)
    if scheme == "none":
        return None
    if scheme == "inverse":
        w = counts.sum() / (len(counts) * counts)
    elif scheme == "effective":
        w = (1.0 - beta) / (1.0 - np.power(beta, counts))
    else:
        raise ValueError(scheme)
    w = w / w.sum() * len(counts)
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., ICCV 2017) with optional per-class alpha weights."""

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.register_buffer("alpha", alpha if alpha is not None else None)
        self.gamma, self.ls = gamma, label_smoothing

    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), dim=1)
        ce = F.nll_loss(logp, target, reduction="none")
        if self.ls > 0:
            ce = (1 - self.ls) * ce - self.ls * logp.mean(1)
        pt = logp.gather(1, target[:, None]).squeeze(1).exp()
        loss = (1 - pt) ** self.gamma * ce
        if self.alpha is not None:
            loss = loss * self.alpha[target]
            return loss.sum() / self.alpha[target].sum()
        return loss.mean()


def build_loss(cfg, train_counts, device):
    w = class_weights(train_counts, cfg.class_weighting, cfg.cb_beta)
    w = None if w is None else w.to(device)
    if cfg.loss == "ce":
        return nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.label_smoothing), w
    if cfg.loss == "focal":
        return FocalLoss(w, cfg.focal_gamma, cfg.label_smoothing).to(device), w
    raise ValueError(cfg.loss)
