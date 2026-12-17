"""Original-vs-improved comparison: tables (CSV/Markdown/JSON) and figures, built only from saved run outputs.

    python -m skinlesion.compare results
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASSES, PAPER_RESULTS

# Assignment-2 run (same split / budget) - from github_repo/results/test_results.txt
ASSIGNMENT2 = {"accuracy": 0.4745, "precision": 0.3269, "recall": 0.3191, "macro_f1": 0.3165, "auc_macro_ovr": 0.7973,
               "balanced_accuracy": 0.3191}
ORDER = ["baseline", "improved_no_pretrain", "improved"]
LABEL = {"baseline": "Original (baseline)", "improved": "Improved", "improved_no_pretrain": "Improved w/o pretraining (ablation)"}
COLOR = {"baseline": "#8C8C8C", "improved_no_pretrain": "#E0A030", "improved": "#1F6FB4"}


def load_runs(out: Path) -> dict:
    runs = {}
    for p in sorted(out.glob("*/results.json")):
        r = json.load(open(p))
        hist = p.parent / "history.csv"
        r["history"] = pd.read_csv(hist).to_dict("list") if hist.exists() else {}
        runs[r["name"]] = r
    return dict(sorted(runs.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else 99))


def fmt(v, d=4):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def comparison_table(runs: dict) -> pd.DataFrame:
    rows = {}
    for n, r in runs.items():
        t, c = r["test"], r["compute"]
        cfg = r["config"]
        arch = "PSA-ECA ResNet-style (Liu et al. 2025), " + ("ImageNet-initialised, dropout 0.3" if cfg["pretrained"] else
                                                             ("random init, dropout 0.3" if cfg["dropout"] else "random init"))
        rows[LABEL.get(n, n)] = {
            "Architecture": arch,
            "Dataset": f"ISIC 2019, same split ({r['n_train']}/{r['n_val']}/{r['n_test']})",
            "Loss": "CE" if cfg["loss"] == "ce" else f"focal (g={cfg['focal_gamma']}) + class-balanced weights",
            "Augmentation": "crop + h-flip" if cfg["augmentation"] == "paper" else "crop/scale, h+v flip, rotation, colour jitter",
            "Accuracy": fmt(t["accuracy"]),
            "Accuracy 95% CI": f"{t['ci95']['accuracy'][0]:.3f}-{t['ci95']['accuracy'][1]:.3f}" if "ci95" in t else "-",
            "Macro precision": fmt(t["precision"]),
            "Macro recall (sensitivity)": fmt(t["recall"]),
            "Macro F1": fmt(t["macro_f1"]),
            "Macro F1 95% CI": f"{t['ci95']['macro_f1'][0]:.3f}-{t['ci95']['macro_f1'][1]:.3f}" if "ci95" in t else "-",
            "Balanced accuracy": fmt(t["balanced_accuracy"]),
            "Macro AUC (OvR)": fmt(t["auc_macro_ovr"]),
            "Cohen kappa": fmt(t["cohen_kappa"]),
            "Malignant sensitivity": fmt(t["binary"]["sensitivity"]),
            "Malignant specificity": fmt(t["binary"]["specificity"]),
            "Classes with zero recall": ", ".join(t["classes_with_zero_recall"]) or "none",
            "Macro F1 with TTA": fmt(r["test_tta"]["macro_f1"]),
            "Best epoch / selected by": f"{r['best_epoch']} / val {r['select_metric']}",
            "Parameters (M)": fmt(c["params_m"], 2),
            "GFLOPs / image": fmt(c["gflops_per_image"], 2),
            "Training time (total)": f"{c['train_time_total_s']/60:.1f} min ({c['train_time_per_epoch_s']:.0f} s/epoch)",
            "Inference (ms/img, batched, " + ("GPU" if c["gpu"] else "CPU") + ")": fmt(c["test_ms_per_image_batched"], 2),
            "Latency (ms, 1 img, " + ("GPU" if c["gpu"] else "CPU") + ")": fmt(c["latency_ms_batch1_device"], 1),
            "Latency (ms, 1 img, CPU)": fmt(c["latency_ms_batch1_cpu"], 1),
            "Checkpoint size (MB)": fmt(c["checkpoint_mb"], 1),
        }
    return pd.DataFrame(rows)


def per_class_table(runs: dict) -> pd.DataFrame:
    rec = []
    for n, r in runs.items():
        for c in CLASSES:
            pc = r["test"]["per_class"][c]
            rec.append({"model": LABEL.get(n, n), "class": c, **{k: round(v, 4) if isinstance(v, float) else v for k, v in pc.items()}})
    return pd.DataFrame(rec)


def significance(out: Path, runs: dict) -> dict:
    from .metrics import mcnemar
    res = {}
    if "baseline" not in runs:
        return res
    yb = np.load(out / "baseline" / "test_labels.npy"); pb = np.load(out / "baseline" / "test_probs.npy").argmax(1)
    for n in runs:
        if n == "baseline" or not (out / n / "test_probs.npy").exists():
            continue
        y = np.load(out / n / "test_labels.npy")
        if not np.array_equal(y, yb):
            continue
        res[n] = mcnemar(y, pb, np.load(out / n / "test_probs.npy").argmax(1))
    return res


# ------------------------------------------------------------------ figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    return plt


def fig_metrics(runs, path):
    plt = _plt()
    keys = [("accuracy", "Accuracy"), ("precision", "Macro P"), ("recall", "Macro R"), ("macro_f1", "Macro F1"),
            ("balanced_accuracy", "Bal. acc"), ("auc_macro_ovr", "Macro AUC")]
    x = np.arange(len(keys)); w = 0.8 / max(len(runs), 1)
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for i, (n, r) in enumerate(runs.items()):
        vals = [r["test"][k] for k, _ in keys]
        b = ax.bar(x + (i - (len(runs) - 1) / 2) * w, vals, w, label=LABEL.get(n, n), color=COLOR.get(n))
        for bb, v in zip(b, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.scatter(x[:4], [PAPER_RESULTS[k] for k, _ in keys[:4]], marker="_", s=900, c="crimson", zorder=5, label="Liu et al. (reported)")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in keys]); ax.set_ylim(0, 1.05); ax.set_ylabel("Test score")
    ax.set_title("Original vs improved model - ISIC 2019 test split"); ax.legend(fontsize=8, ncol=2, loc="upper left")
    plt.tight_layout(); plt.savefig(path); plt.close(fig)


def fig_per_class(runs, path, metric="recall"):
    plt = _plt()
    x = np.arange(len(CLASSES)); w = 0.8 / max(len(runs), 1)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (n, r) in enumerate(runs.items()):
        vals = [r["test"]["per_class"][c][metric] for c in CLASSES]
        ax.bar(x + (i - (len(runs) - 1) / 2) * w, vals, w, label=LABEL.get(n, n), color=COLOR.get(n))
    sup = list(runs.values())[0]["test"]["per_class"]
    ax.set_xticks(x); ax.set_xticklabels([f"{c}\n(n={sup[c]['support']})" for c in CLASSES])
    ax.set_ylim(0, 1); ax.set_ylabel(f"Per-class {metric}"); ax.legend(fontsize=8)
    ax.set_title(f"Per-class {metric} - minority classes (AK, DF, VASC, SCC) are the target of the improvement")
    plt.tight_layout(); plt.savefig(path); plt.close(fig)


def fig_confusion(runs, path):
    plt = _plt()
    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 4.6))
    axes = np.atleast_1d(axes)
    for ax, (n, r) in zip(axes, runs.items()):
        cm = np.array(r["test"]["confusion_matrix"], dtype=float)
        cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=45, fontsize=8)
        ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{LABEL.get(n, n)}\n(row-normalised)", fontsize=10)
    plt.tight_layout(); plt.savefig(path); plt.close(fig)


def fig_curves(runs, path):
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for n, r in runs.items():
        h = r["history"]
        if not h:
            continue
        c = COLOR.get(n)
        ax[0].plot(h["epoch"], h["train_loss"], "--", c=c, label=f"{LABEL.get(n, n)} train")
        ax[0].plot(h["epoch"], h["val_loss"], "-", c=c, label=f"{LABEL.get(n, n)} val")
        ax[1].plot(h["epoch"], h["train_acc"], "--", c=c); ax[1].plot(h["epoch"], h["val_acc"], "-", c=c, label=LABEL.get(n, n))
        ax[2].plot(h["epoch"], h["val_macro_f1"], "-o", c=c, ms=3, label=LABEL.get(n, n))
    ax[0].set_title("Loss (train dashed: training objective; val: plain CE)"); ax[1].set_title("Accuracy (dashed = train)")
    ax[2].set_title("Validation macro-F1")
    for a in ax:
        a.set_xlabel("Epoch")
    ax[0].legend(fontsize=7); ax[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(path); plt.close(fig)


def fig_robustness(rob, path):
    plt = _plt()
    names = [n for n in ORDER if n in rob] + [n for n in rob if n not in ORDER]
    perts = list(next(iter(rob.values())).keys())
    y = np.arange(len(perts)); h = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(perts) + 1.5))
    for i, n in enumerate(names):
        ax.barh(y + (i - (len(names) - 1) / 2) * h, [rob[n][p]["macro_f1"] for p in perts], h, label=LABEL.get(n, n), color=COLOR.get(n))
    ax.set_yticks(y); ax.set_yticklabels(perts); ax.invert_yaxis(); ax.set_xlabel("Test macro-F1")
    ax.set_title("Robustness to image variations (same test images, perturbed)"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(path); plt.close(fig)


def build_all(out) -> dict:
    out = Path(out)
    runs = load_runs(out)
    if not runs:
        print("No results.json found under", out); return {}
    figs = out / "figures"; figs.mkdir(exist_ok=True)
    tab = comparison_table(runs)
    tab.to_csv(out / "comparison.csv")
    pct = per_class_table(runs); pct.to_csv(out / "per_class.csv", index=False)
    md = ["| Evaluation criterion | " + " | ".join(tab.columns) + " |", "|---" * (len(tab.columns) + 1) + "|"]
    md += [f"| {i} | " + " | ".join(str(v) for v in row) + " |" for i, row in tab.iterrows()]
    (out / "comparison.md").write_text("\n".join(md), encoding="utf8")
    fig_metrics(runs, figs / "metrics_comparison.png")
    fig_per_class(runs, figs / "per_class_recall.png", "recall")
    fig_per_class(runs, figs / "per_class_f1.png", "f1")
    fig_confusion(runs, figs / "confusion_matrices.png")
    fig_curves(runs, figs / "learning_curves.png")
    rob = json.load(open(out / "robustness.json")) if (out / "robustness.json").exists() else {}
    if rob:
        fig_robustness(rob, figs / "robustness.png")
    summary = {"runs": {n: {k: v for k, v in r.items() if k != "history"} for n, r in runs.items()},
               "paper": PAPER_RESULTS, "assignment2": ASSIGNMENT2, "significance_vs_baseline": significance(out, runs),
               "robustness": rob}
    json.dump(summary, open(out / "summary.json", "w"), indent=2, default=float)
    print(tab.to_string())
    return summary


if __name__ == "__main__":
    build_all(sys.argv[1] if len(sys.argv) > 1 else "results")
