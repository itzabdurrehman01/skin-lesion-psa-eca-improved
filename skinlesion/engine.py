"""Training / evaluation loops with timing, checkpointing and a full results record per run."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import CLASSES, RunConfig
from .data import class_counts, make_loaders
from .losses import build_loss
from .metrics import compute_metrics
from .models import build_model, count_flops, count_params


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _autocast(device, enabled):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def predict(model, loader, device, amp=True, tta: bool = False):
    """Return (y_true, probs, seconds). tta = average over identity + h-flip + v-flip."""
    model.eval()
    ys, ps = [], []
    _sync(device); t0 = time.perf_counter()
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = model(xb).float()
            prob = F.softmax(logits, 1)
            if tta:
                prob = prob + F.softmax(model(torch.flip(xb, [3])).float(), 1) + F.softmax(model(torch.flip(xb, [2])).float(), 1)
                prob = prob / 3
        ps.append(prob.float().cpu().numpy()); ys += list(yb.numpy() if hasattr(yb, "numpy") else yb)
    _sync(device)
    return np.array(ys), np.concatenate(ps), time.perf_counter() - t0


def _lr_lambda(cfg: RunConfig, steps_per_epoch: int):
    total = cfg.epochs * steps_per_epoch
    warm = cfg.warmup_epochs * steps_per_epoch

    def f(step):
        if cfg.scheduler == "none":
            return 1.0
        if step < warm:
            return (step + 1) / max(warm, 1)
        prog = (step - warm) / max(total - warm, 1)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * prog))  # cosine to 1% of the base LR
    return f


def measure_latency(model, device, image_size=224, batch=1, reps=30, warmup=5) -> float:
    """Median milliseconds per forward pass for `batch` images."""
    model.eval()
    x = torch.randn(batch, 3, image_size, image_size, device=device)
    times = []
    with torch.no_grad():
        for i in range(warmup + reps):
            _sync(device); t0 = time.perf_counter()
            model(x)
            _sync(device)
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def train_and_evaluate(cfg: RunConfig, train_df, val_df, test_df, out_dir, device=None, log=print) -> dict:
    """Train one configuration, keep its best checkpoint, evaluate on the test split and save everything."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.amp and device.type == "cuda"
    seed_everything(cfg.seed)

    model, transfer = build_model(cfg, len(CLASSES))
    model.to(device)
    train_loader, val_loader, test_loader = make_loaders(train_df, val_df, test_df, cfg, device.type)
    counts = class_counts(train_df)
    criterion, weights = build_loss(cfg, counts, device)
    if cfg.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        decay = [p for n, p in model.named_parameters() if p.ndim > 1]
        no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg, len(train_loader)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    json.dump(cfg.to_dict(), open(out_dir / "config.json", "w"), indent=2)
    log(f"[{cfg.name}] train/val/test = {len(train_df)}/{len(val_df)}/{len(test_df)} | device {device} | "
        f"params {count_params(model)/1e6:.2f} M | transfer {transfer}")
    if weights is not None:
        log(f"[{cfg.name}] class weights: " + ", ".join(f"{c}={w:.2f}" for c, w in zip(CLASSES, weights.cpu().numpy())))

    history, best, best_epoch = [], -1.0, 0
    best_path = out_dir / "best_model.pt"
    t_train0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        _sync(device); t0 = time.perf_counter()
        tl = tc = tn = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with _autocast(device, use_amp):
                out = model(xb)
            loss = criterion(out.float(), yb)
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * xb.size(0); tc += (out.argmax(1) == yb).sum().item(); tn += xb.size(0)
        _sync(device); train_sec = time.perf_counter() - t0
        yv, pv, _ = predict(model, val_loader, device, use_amp)
        # plain (unweighted) cross-entropy on validation so the curves of all runs are comparable
        vloss = float(F.nll_loss(torch.log(torch.as_tensor(pv).clamp_min(1e-8)), torch.as_tensor(yv, dtype=torch.long)).item())
        vm = compute_metrics(yv, pv)
        score = vm[cfg.select_metric]
        row = {"epoch": epoch, "train_loss": tl / tn, "train_acc": tc / tn, "val_loss": vloss, "val_acc": vm["accuracy"],
               "val_macro_f1": vm["macro_f1"], "val_bal_acc": vm["balanced_accuracy"], "lr": opt.param_groups[0]["lr"],
               "epoch_seconds": time.perf_counter() - t0, "train_seconds": train_sec}
        history.append(row)
        flag = ""
        if score > best:
            best, best_epoch, flag = score, epoch, "  *best*"
            torch.save({"model_state_dict": model.state_dict(), "config": cfg.to_dict(), "classes": CLASSES,
                        "epoch": epoch, "val_score": score, "select_metric": cfg.select_metric}, best_path)
        log(f"[{cfg.name}] ep {epoch:02d}/{cfg.epochs} | train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} | "
            f"val loss {vloss:.4f} acc {vm['accuracy']:.4f} mF1 {vm['macro_f1']:.4f} | {row['epoch_seconds']:.0f}s{flag}")
    total_train_sec = time.perf_counter() - t_train0
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    # ---------------- test evaluation with the best-validation checkpoint
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    yt, pt, test_sec = predict(model, test_loader, device, use_amp)
    test = compute_metrics(yt, pt, bootstrap=1000, seed=cfg.seed)
    yt2, pt2, tta_sec = predict(model, test_loader, device, use_amp, tta=True)
    test_tta = compute_metrics(yt2, pt2)
    np.save(out_dir / "test_probs.npy", pt); np.save(out_dir / "test_labels.npy", yt)
    pd.DataFrame(test["confusion_matrix"], index=CLASSES, columns=CLASSES).to_csv(out_dir / "test_confusion_matrix.csv")

    cpu = torch.device("cpu")
    model_cpu = build_model(cfg, len(CLASSES), load_pretrained=False)[0]
    model_cpu.load_state_dict({k: v.cpu() for k, v in ck["model_state_dict"].items()})
    results = {
        "name": cfg.name, "description": cfg.description, "config": cfg.to_dict(),
        "best_epoch": ck["epoch"], "best_val_score": ck["val_score"], "select_metric": cfg.select_metric,
        "transfer_learning": transfer,
        "train_class_counts": dict(zip(CLASSES, counts.tolist())),
        "class_weights": None if weights is None else dict(zip(CLASSES, weights.cpu().numpy().round(4).tolist())),
        "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
        "test": test, "test_tta": {k: test_tta[k] for k in ("accuracy", "precision", "recall", "macro_f1", "balanced_accuracy", "auc_macro_ovr")},
        "compute": {
            "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "params": count_params(model), "params_m": round(count_params(model) / 1e6, 3),
            "gflops_per_image": None if (fl := count_flops(model_cpu)) is None else round(fl / 1e9, 3),
            "train_time_total_s": round(total_train_sec, 1),
            "train_time_per_epoch_s": round(total_train_sec / cfg.epochs, 1),
            "test_inference_total_s": round(test_sec, 2),
            "test_ms_per_image_batched": round(test_sec / len(yt) * 1000, 3),
            "tta_ms_per_image_batched": round(tta_sec / len(yt) * 1000, 3),
            "latency_ms_batch1_device": round(measure_latency(model, device), 2),
            "latency_ms_batch1_cpu": round(measure_latency(model_cpu, cpu, reps=10, warmup=2), 2),
            "checkpoint_mb": round(best_path.stat().st_size / 2**20, 1),
        },
    }
    json.dump(results, open(out_dir / "results.json", "w"), indent=2, default=float)
    log(f"[{cfg.name}] TEST acc {test['accuracy']:.4f} | P {test['precision']:.4f} R {test['recall']:.4f} "
        f"mF1 {test['macro_f1']:.4f} | AUC {test['auc_macro_ovr']:.4f} | train {total_train_sec/60:.1f} min")
    return results
