"""Fit the parts of the image analyser that are not network weights, then report its scores on the untouched test set.

    python scripts/train_lab.py --part main     # first: the two 64 px networks
    python scripts/train_gate.py                # and the "is this a skin lesion?" check
    python scripts/build_analyser.py            # then this (about 7 minutes)

Chosen on the validation set: each network's temperature, the mixing weight (macro-F1), the malignancy alert level
(highest level that still catches 90 % of malignant validation images) and the limit for "unfamiliar" images (99.5th percentile).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image  # noqa: E402
from skinlesion.lab import gate as G  # noqa: E402
from skinlesion.lab.data import CLASSES, load, load_display  # noqa: E402
from skinlesion.lab.diagnose import MALIGNANT, MEMBERS, combine, tta_logits_embed  # noqa: E402
from skinlesion.lab.train import ece, fit_temperature, load_run  # noqa: E402
from skinlesion.metrics import compute_metrics, macro_f1  # noqa: E402

TARGET_SENSITIVITY = 0.90


def alert_stats(p, y, level):
    mal = np.isin(y, [CLASSES.index(c) for c in MALIGNANT])
    flag = p[:, [CLASSES.index(c) for c in MALIGNANT]].sum(1) >= level
    return {"sensitivity": float(flag[mal].mean()), "specificity": float((~flag[~mal]).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", default=str(ROOT / "results_lab"))
    ap.add_argument("--limit", type=int, help="use only this many images per split, to check the code quickly")
    a = ap.parse_args()
    torch.set_num_threads(8)
    lab = Path(a.lab)
    logits = {"val": [], "test": []}
    z = {"train": [], "val": [], "test": []}
    ys, temps = {}, []
    for n in MEMBERS:
        model, spec, _ = load_run(lab / n)
        data = load(size=spec.size, limit=a.limit)
        for part in ("train", "val", "test"):
            s = getattr(data, part)
            lo, em = tta_logits_embed(model, data.normalize(s.x))
            z[part].append(em.numpy())
            ys[part] = s.y.numpy()
            if part != "train":
                logits[part].append(lo)
        lv = logits["val"][-1]
        temps.append(fit_temperature(lv.reshape(-1, len(CLASSES)), torch.from_numpy(np.tile(ys["val"], 8))))
        print(f"{n}: temperature {temps[-1]:.3f}", flush=True)
    grid = np.linspace(0, 1, 11)
    f1s = [macro_f1(ys["val"], combine(logits["val"], temps, (1 - w, w)).numpy().argmax(1), len(CLASSES)) for w in grid]
    w = float(grid[int(np.argmax(f1s))])
    weights = [1 - w, w]
    pv, pt = (combine(logits[k], temps, weights).numpy() for k in ("val", "test"))

    mi = [CLASSES.index(c) for c in MALIGNANT]
    mv = np.sort(pv[np.isin(ys["val"], mi)][:, mi].sum(1))
    level = float(mv[int(np.floor((1 - TARGET_SENSITIVITY) * len(mv)))])

    Z = {k: np.concatenate(v, 1) for k, v in z.items()}
    mu = Z["train"].mean(0)
    cov = np.cov((Z["train"] - mu).T)
    cov = 0.9 * cov + 0.1 * np.trace(cov) / len(cov) * np.eye(len(cov))   # shrinkage keeps the inverse stable
    prec = np.linalg.inv(cov)
    dist = {k: np.sqrt(np.einsum("ij,jk,ik->i", v - mu, prec, v - mu)) for k, v in Z.items()}
    limit = float(np.percentile(dist["val"], 99.5))

    odd = dist["test"] > limit
    if G.available(lab):          # both checks together, as the app uses them
        gate = G.Gate(lab)
        odd |= np.array([not gate.is_lesion(Image.fromarray(im)) for im in load_display(split="test")[0][:len(odd)]])

    test = compute_metrics(ys["test"], pt, CLASSES, bootstrap=500)
    meta = {"members": list(MEMBERS), "temperatures": temps, "weights": weights, "alert_level": level, "distance_limit": limit,
            "val_macro_f1": float(max(f1s)), "test": test, "test_ece": ece(pt, ys["test"])[0],
            "alert_val": alert_stats(pv, ys["val"], level), "alert_test": alert_stats(pt, ys["test"], level),
            "test_unfamiliar_rate": float(odd.mean()),
            "members_test": {n: compute_metrics(ys["test"], combine([lo], [t], [1.0]).numpy(), CLASSES)
                             for n, lo, t in zip(MEMBERS, logits["test"], temps)}}
    out = lab / "analyser"
    out.mkdir(exist_ok=True)
    json.dump(meta, open(out / "analyser.json", "w"), indent=1)
    zn = Z["train"] / np.linalg.norm(Z["train"], axis=1, keepdims=True)
    np.savez_compressed(out / "reference.npz", mu=mu.astype(np.float32), prec=prec.astype(np.float32),
                        z=zn.astype(np.float16), y=ys["train"].astype(np.uint8))
    print(f"weights {weights}  alert level {level:.3f}  distance limit {limit:.1f}")
    print(f"test: accuracy {test['accuracy']:.4f}  balanced {test['balanced_accuracy']:.4f}  macro-F1 {test['macro_f1']:.4f}  "
          f"AUC {test['auc_macro_ovr']:.4f}  ECE {meta['test_ece']:.3f}")
    print("alert on test:", meta["alert_test"], " unfamiliar:", meta["test_unfamiliar_rate"])


if __name__ == "__main__":
    main()
