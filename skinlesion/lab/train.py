"""One training run on DermaMNIST: optimiser, schedule, loss, sampler, augmentation and regularisation are all
set by a RunSpec, so every experiment changes exactly one thing against a reference recipe."""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..losses import FocalLoss, class_weights
from ..metrics import compute_metrics, macro_f1
from ..models import count_flops, count_params
from .data import CLASSES, Derma, augment
from .models import ARCH_LABEL, build


@dataclass
class RunSpec:
    name: str
    arch: str = "cnn"
    title: str = ""                 # label shown in the app
    group: str = "zoo"              # zoo | an experiment name
    variant: str = ""               # the value that changes inside an experiment
    width: int = 16
    epochs: int = 15
    batch_size: int = 64
    optimizer: str = "adamw"        # sgd | momentum | adam | adamw | rmsprop
    lr: float = 1e-3
    weight_decay: float = 5e-4
    scheduler: str = "cosine"       # cosine | constant | step
    warmup_epochs: int = 0
    loss: str = "ce"                # ce | wce (inverse-frequency weights) | focal (class-balanced focal)
    sampler: str = "shuffle"        # shuffle | balanced
    aug: str = "flip"               # none | flip | strong
    dropout: float = 0.2
    bn: bool = True
    label_smoothing: float = 0.0
    select: str = "macro_f1"        # metric on the validation set that picks the saved epoch
    seed: int = 0
    size: int = 32
    note: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return RunSpec(**{k: v for k, v in d.items() if k in RunSpec.__dataclass_fields__})


def make_optimizer(spec: RunSpec, params):
    wd = spec.weight_decay
    if spec.optimizer == "sgd":
        return torch.optim.SGD(params, spec.lr, weight_decay=wd)
    if spec.optimizer == "momentum":
        return torch.optim.SGD(params, spec.lr, momentum=0.9, nesterov=True, weight_decay=wd)
    if spec.optimizer == "adam":
        return torch.optim.Adam(params, spec.lr, weight_decay=wd)
    if spec.optimizer == "adamw":
        return torch.optim.AdamW(params, spec.lr, weight_decay=wd)
    if spec.optimizer == "rmsprop":
        return torch.optim.RMSprop(params, spec.lr, weight_decay=wd)
    raise ValueError(spec.optimizer)


def lr_factor(spec: RunSpec, step: int, total: int, per_epoch: int) -> float:
    warm = spec.warmup_epochs * per_epoch
    if warm and step < warm:
        return (step + 1) / warm
    if spec.scheduler == "constant":
        return 1.0
    if spec.scheduler == "step":  # x0.1 at 50 % and 75 % of training
        return 0.1 ** sum(step >= total * f for f in (0.5, 0.75))
    t = (step - warm) / max(1, total - warm)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def make_loss(spec: RunSpec, counts):
    if spec.loss == "ce":
        return nn.CrossEntropyLoss(label_smoothing=spec.label_smoothing)
    if spec.loss == "wce":
        return nn.CrossEntropyLoss(weight=class_weights(counts, "inverse"), label_smoothing=spec.label_smoothing)
    if spec.loss == "focal":
        return FocalLoss(class_weights(counts, "effective", 0.999), 2.0, spec.label_smoothing)
    raise ValueError(spec.loss)


@torch.no_grad()
def logits_of(model, data: Derma, x_uint8: torch.Tensor, bs: int = 256) -> torch.Tensor:
    model.eval()
    return torch.cat([model(data.normalize(x_uint8[i:i + bs])) for i in range(0, len(x_uint8), bs)])


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> tuple[float, list]:
    """Expected calibration error and the reliability-diagram bins."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    out, total = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, c = float((pred[m] == y[m]).mean()), float(conf[m].mean())
            total += m.mean() * abs(acc - c)
            out.append({"lo": float(lo), "hi": float(hi), "acc": acc, "conf": c, "n": int(m.sum())})
    return float(total), out


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Temperature scaling (Guo et al. 2017): one scalar fitted on validation logits by minimising NLL."""
    t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.exp().detach())


def fgsm_curve(model, data: Derma, n: int = 500, eps=(0, 1, 2, 4, 8)) -> list:
    """Accuracy under the fast gradient sign attack (Goodfellow et al. 2015); eps in 1/255 pixel units."""
    x8, y = data.test.x[:n], data.test.y[:n]
    x01 = (x8.float() / 255).requires_grad_(True)
    model.eval()
    norm = lambda z: (z - data.mean[:, None, None]) / data.std[:, None, None]  # noqa: E731
    F.cross_entropy(model(norm(x01)), y).backward()
    sign = x01.grad.sign()
    out = []
    with torch.no_grad():
        for e in eps:
            xa = (x01 + e / 255 * sign).clamp(0, 1)
            out.append({"eps": e, "accuracy": float((model(norm(xa)).argmax(1) == y).float().mean())})
    return out


def latency_ms(model, size: int, reps: int = 30) -> float:
    model.eval()
    x = torch.randn(1, 3, size, size)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        t = time.perf_counter()
        for _ in range(reps):
            model(x)
    return (time.perf_counter() - t) / reps * 1000


def train(spec: RunSpec, data: Derma, out_dir: str | Path | None = None,
          on_epoch: Callable[[dict], None] | None = None, should_stop: Callable[[], bool] | None = None,
          full_eval: bool = True, log=print) -> dict:
    torch.manual_seed(spec.seed)
    np.random.seed(spec.seed)
    gen = torch.Generator().manual_seed(spec.seed)
    model = build(spec.arch, len(CLASSES), size=spec.size, width=spec.width, dropout=spec.dropout, bn=spec.bn)
    opt = make_optimizer(spec, model.parameters())
    counts = data.counts()
    crit = make_loss(spec, counts)
    xtr, ytr = data.train.x, data.train.y
    n = len(ytr)
    per_epoch = math.ceil(n / spec.batch_size)
    total = per_epoch * spec.epochs
    base_lrs = [g["lr"] for g in opt.param_groups]
    sample_w = torch.tensor(1.0 / counts, dtype=torch.float)[ytr]

    hist, best, best_state, step = [], -1.0, None, 0
    t_start = time.perf_counter()
    for ep in range(1, spec.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        order = (torch.multinomial(sample_w, n, replacement=True, generator=gen) if spec.sampler == "balanced"
                 else torch.randperm(n, generator=gen))
        tl, tc, seen, gnorm = 0.0, 0, 0, 0.0
        for i in range(0, n, spec.batch_size):
            idx = order[i:i + spec.batch_size]
            if len(idx) < 2:
                continue
            xb = augment(data.normalize(xtr[idx]), spec.aug, gen)
            yb = ytr[idx]
            f = lr_factor(spec, step, total, per_epoch)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * f
            out = model(xb)
            loss = crit(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm += float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
            opt.step()
            step += 1
            if not math.isfinite(loss.item()):
                break
            tl += loss.item() * len(yb)
            tc += int((out.argmax(1) == yb).sum())
            seen += len(yb)
        train_time = time.perf_counter() - t0
        vl = logits_of(model, data, data.val.x)
        vp = vl.argmax(1).numpy()
        yv = data.val.y.numpy()
        val_f1 = macro_f1(yv, vp, len(CLASSES))
        rec = [float((vp[yv == c] == c).mean()) for c in range(len(CLASSES)) if (yv == c).any()]
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"],
               "train_loss": tl / max(seen, 1) if seen else float("nan"), "train_acc": tc / max(seen, 1),
               "val_loss": float(F.cross_entropy(vl, data.val.y)), "val_acc": float((vp == yv).mean()),
               "val_macro_f1": val_f1, "val_balanced_acc": float(np.mean(rec)),
               "grad_norm": gnorm / per_epoch, "epoch_time_s": train_time}
        score = row["val_macro_f1"] if spec.select == "macro_f1" else row["val_acc"]
        row["best"] = score > best
        if row["best"]:
            best, best_state = score, copy.deepcopy(model.state_dict())
        hist.append(row)
        log(f"[{spec.name}] epoch {ep}/{spec.epochs} loss {row['train_loss']:.3f} train acc {row['train_acc']:.3f} "
            f"val acc {row['val_acc']:.3f} val F1 {val_f1:.3f} ({train_time:.1f}s)")
        if on_epoch:
            on_epoch(row)
        if (should_stop and should_stop()) or not math.isfinite(row["train_loss"]):
            break
    total_time = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    tl_ = logits_of(model, data, data.test.x)
    probs = F.softmax(tl_, 1).numpy()
    yt = data.test.y.numpy()
    res = {"name": spec.name, "spec": spec.to_dict(), "label": spec.title or ARCH_LABEL[spec.arch],
           "test": compute_metrics(yt, probs, CLASSES, bootstrap=200 if full_eval else 0),
           "best_epoch": int(max(hist, key=lambda r: r["val_macro_f1"] if spec.select == "macro_f1" else r["val_acc"])["epoch"]),
           "epochs_run": len(hist), "train_time_s": total_time,
           "params": count_params(model), "flops": count_flops(model, spec.size)}
    if full_eval:
        vlog = logits_of(model, data, data.val.x)
        T = fit_temperature(vlog, data.val.y)
        e_raw, bins_raw = ece(probs, yt)
        e_cal, bins_cal = ece(F.softmax(tl_ / T, 1).numpy(), yt)
        res["calibration"] = {"temperature": T, "ece": e_raw, "ece_scaled": e_cal, "bins": bins_raw, "bins_scaled": bins_cal,
                              "nll": float(F.cross_entropy(tl_, data.test.y)),
                              "nll_scaled": float(F.cross_entropy(tl_ / T, data.test.y))}
        res["fgsm"] = fgsm_curve(model, data)
        res["latency_ms"] = latency_ms(model, spec.size)
        res["majority_baseline_acc"] = float((yt == np.bincount(data.train.y.numpy()).argmax()).mean())

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"spec": spec.to_dict(), "state_dict": model.state_dict(), "mean": data.mean, "std": data.std,
                    "classes": CLASSES}, out / "model.pt")
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        np.save(out / "test_probs.npy", probs.astype(np.float32))
        json.dump(res, open(out / "metrics.json", "w"), indent=1)
    res["history"] = hist
    res["model"] = model
    return res


def load_run(path: str | Path):
    ck = torch.load(Path(path) / "model.pt", map_location="cpu", weights_only=False)
    spec = RunSpec.from_dict(ck["spec"])
    model = build(spec.arch, len(ck["classes"]), size=spec.size, width=spec.width, dropout=spec.dropout, bn=spec.bn)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), spec, ck
