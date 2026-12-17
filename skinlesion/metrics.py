"""Classification metrics for the 8-class problem plus the malignant-vs-benign clinical view."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .config import CLASSES, MALIGNANT


# ------------------------------------------------------------------ numpy implementations (no scikit-learn needed)
def confusion_matrix(y_true, y_pred, labels):
    k = len(labels)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def _prf(cm):
    tp = np.diag(cm).astype(float)
    pred, true = cm.sum(0).astype(float), cm.sum(1).astype(float)
    p = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    r = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    return p, r, f, true.astype(int)


def binary_auc(y, score):
    """ROC AUC via the Mann-Whitney U statistic (ties handled by average ranks)."""
    y = np.asarray(y).astype(bool)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        raise ValueError("AUC needs both classes")
    r = rankdata(score)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def cohen_kappa(cm):
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else 0.0


def macro_f1(y_true, y_pred, k):
    return float(_prf(confusion_matrix(y_true, y_pred, list(range(k))))[2].mean())


def compute_metrics(y_true, probs, classes=CLASSES, bootstrap: int = 0, seed: int = 0) -> dict:
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    y_pred = probs.argmax(1)
    labels = list(range(len(classes)))
    cm = confusion_matrix(y_true, y_pred, labels)
    p, r, f, s = _prf(cm)
    present = s > 0
    acc = float(np.trace(cm) / max(cm.sum(), 1))
    out = {
        "accuracy": acc,
        "precision": float(p.mean()), "recall": float(r.mean()), "macro_f1": float(f.mean()),
        "weighted_f1": float((f * s).sum() / max(s.sum(), 1)),
        "balanced_accuracy": float(r[present].mean()) if present.any() else 0.0,
        "cohen_kappa": cohen_kappa(cm),
        "n": int(len(y_true)),
        "confusion_matrix": cm.tolist(),
        "per_class": {},
    }
    aucs = []
    for i, c in enumerate(classes):
        tn = cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        try:
            auc = binary_auc(y_true == i, probs[:, i]); aucs.append(auc)
        except ValueError:
            auc = float("nan")
        out["per_class"][c] = {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i]),
                               "specificity": float(tn / max(tn + fp, 1)), "auc": auc}
    out["auc_macro_ovr"] = float(np.mean(aucs)) if len(aucs) == len(classes) else float("nan")
    out["classes_with_zero_recall"] = [c for c in classes if out["per_class"][c]["recall"] == 0 and out["per_class"][c]["support"] > 0]

    # malignant (MEL, BCC, AK, SCC) vs benign view - summed class probabilities
    mal_idx = [i for i, c in enumerate(classes) if c in MALIGNANT]
    yb = np.isin(y_true, mal_idx).astype(int)
    pb = probs[:, mal_idx].sum(1)
    predb = np.isin(y_pred, mal_idx).astype(int)
    tp = int(((predb == 1) & (yb == 1)).sum()); fn = int(((predb == 0) & (yb == 1)).sum())
    tn = int(((predb == 0) & (yb == 0)).sum()); fp = int(((predb == 1) & (yb == 0)).sum())
    out["binary"] = {"sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1), "tp": tp, "fn": fn, "tn": tn, "fp": fp}
    try:
        out["binary"]["auc"] = binary_auc(yb, pb)
    except ValueError:
        out["binary"]["auc"] = float("nan")

    if bootstrap:
        rng = np.random.default_rng(seed)
        acc, f1s = [], []
        n = len(y_true)
        for _ in range(bootstrap):
            idx = rng.integers(0, n, n)
            acc.append(float((y_true[idx] == y_pred[idx]).mean()))
            f1s.append(macro_f1(y_true[idx], y_pred[idx], len(classes)))
        out["ci95"] = {"accuracy": [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))],
                       "macro_f1": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))]}
    return out


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact-binomial / chi-square McNemar test on paired correctness of two models."""
    from scipy.stats import binomtest, chi2
    a = np.asarray(pred_a) == np.asarray(y_true)
    b = np.asarray(pred_b) == np.asarray(y_true)
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    if n01 + n10 == 0:
        return {"a_only_correct": n01, "b_only_correct": n10, "p_value": 1.0}
    if n01 + n10 < 25:
        p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue
    else:
        stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
        p = float(1 - chi2.cdf(stat, 1))
    return {"a_only_correct": n01, "b_only_correct": n10, "p_value": float(p)}
