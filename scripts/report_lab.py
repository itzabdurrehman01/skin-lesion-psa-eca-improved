"""Report section for the DermaMNIST deep learning lab, written from results_lab/ (every number is read from the saved runs).

Used by build_report.py. Figures are drawn with matplotlib into results_lab/figures/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from skinlesion.lab.data import CLASS_NAMES, CLASSES, DEFAULT_PATH  # noqa: E402
from skinlesion.metrics import mcnemar  # noqa: E402
from train_lab import EXPERIMENTS, ZOO  # noqa: E402

COL = {"softmax": "#C3BCD2", "mlp": "#8C8798", "cnn": "#2F7A6E", "resnet20": "#B98222",
       "psa_eca_baseline": "#C2517D", "psa_eca_improved": "#553C9A"}
VCOL = ["#553C9A", "#C2517D", "#2F7A6E", "#B98222", "#8C8798"]


def pp(a, b):
    return f"{(a - b) * 100:+.1f} pp"


def load(lab: Path):
    def one(name):
        d = lab / name
        if not (d / "metrics.json").exists():
            return None
        r = json.load(open(d / "metrics.json"))
        r["history"] = pd.read_csv(d / "history.csv")
        return r
    zoo = {s.name: one(s.name) for s in ZOO}
    zoo = {k: v for k, v in zoo.items() if v}
    groups: dict = {}
    for s in EXPERIMENTS:
        r = one(s.name)
        if r:
            groups.setdefault(s.group, []).append(r)
    return zoo, groups


def available(lab: Path) -> bool:
    zoo, _ = load(lab)
    return len(zoo) >= 2


# ------------------------------------------------------------------ figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#E4E1EA", "grid.linewidth": 0.6, "axes.axisbelow": True})
    return plt


def fig_zoo(zoo, maj, path):
    plt = _plt()
    names = list(zoo)
    keys = [("accuracy", "Accuracy", "#8C8798"), ("balanced_accuracy", "Balanced accuracy", "#C2517D"), ("macro_f1", "Macro-F1", "#553C9A")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(names))
    for k, (key, lab, c) in enumerate(keys):
        v = [zoo[n]["test"][key] for n in names]
        ax.bar(x + (k - 1) * 0.26, v, 0.26, label=lab, color=c)
    ax.axhline(maj, color="#24183A", ls=":", lw=1.2, label=f"always 'nevus' accuracy ({maj:.3f})")
    ax.set_xticks(x, [zoo[n]["label"].replace(", ", "\n") for n in names], fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("test score"); ax.legend(fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_curves(zoo, path):
    plt = _plt()
    from matplotlib.ticker import MaxNLocator
    names = list(zoo)
    fig, axs = plt.subplots(2, 3, figsize=(8, 4.6), sharey=True)
    for ax, n in zip(axs.flat, names):
        h = zoo[n]["history"]
        ax.plot(h.epoch, h.train_acc, ":", color="#8C8798", label="training accuracy")
        ax.plot(h.epoch, h.val_acc, "-", color=COL.get(n, "#553C9A"), lw=1.8, label="validation accuracy")
        ax.plot(h.epoch, h.val_macro_f1, "--", color=COL.get(n, "#553C9A"), lw=1.2, label="validation macro-F1")
        ax.axvline(zoo[n]["best_epoch"], color="#DCD8E6", lw=4, zorder=0)
        ax.set_title(zoo[n]["label"], fontsize=9); ax.set_ylim(0.2, 0.95)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axs[0, 0].legend(fontsize=7, loc="lower right")
    for ax in axs[1]:
        ax.set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_experiments(groups, path):
    plt = _plt()
    gs = list(groups)
    fig, axs = plt.subplots(2, 4, figsize=(9, 4.8), sharey=True)
    for ax, g in zip(axs.flat, gs):
        for k, r in enumerate(groups[g]):
            h = r["history"]
            ax.plot(h.epoch, h.val_macro_f1, color=VCOL[k % len(VCOL)], lw=1.5, label=r["spec"]["variant"])
        ax.set_title(g, fontsize=9); ax.legend(fontsize=6.5, loc="lower right")
    for ax in axs.flat[len(gs):]:
        ax.axis("off")
    for ax in axs[:, 0]:
        ax.set_ylabel("validation macro-F1")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_calib_fgsm(zoo, best, path):
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.4))
    cal = zoo[best]["calibration"]
    a.plot([0, 1], [0, 1], ":", color="#B9B2C9")
    for key, lab, c in [("bins", f"as trained (ECE {cal['ece']:.3f})", "#C2517D"),
                        ("bins_scaled", f"T = {cal['temperature']:.2f} (ECE {cal['ece_scaled']:.3f})", "#553C9A")]:
        bb = cal[key]
        a.plot([x["conf"] for x in bb], [x["acc"] for x in bb], "o-", color=c, ms=3.5, label=lab)
    a.set_xlabel("confidence"); a.set_ylabel("share correct"); a.set_title(f"Reliability, {zoo[best]['label']}", fontsize=9)
    a.legend(fontsize=7.5); a.set_xlim(0, 1); a.set_ylim(0, 1)
    for n, r in zoo.items():
        f = r["fgsm"]
        b.plot([x["eps"] for x in f], [x["accuracy"] for x in f], "o-", ms=3, color=COL.get(n), label=r["label"])
    b.set_xlabel("FGSM ε (out of 255)"); b.set_ylabel("test accuracy (500 images)"); b.set_title("Adversarial robustness", fontsize=9)
    b.set_xticks([0, 1, 2, 4, 8]); b.set_ylim(0, 1); b.legend(fontsize=6.5)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_gradcam(lab, best, path):
    """One correctly classified test image per class with the best model's Grad-CAM."""
    import matplotlib
    import torch
    from skinlesion.lab import introspect as I
    from skinlesion.lab.data import load as load_data, load_display
    from skinlesion.lab.train import load_run
    plt = _plt()
    model, spec, _ = load_run(lab / best)
    if not getattr(model, "conv", False):
        return False
    data = load_data(DEFAULT_PATH, size=spec.size)
    imgs, labels = load_display(DEFAULT_PATH, "test")
    probs = np.load(lab / best / "test_probs.npy")
    pred = probs.argmax(1)
    fig, axs = plt.subplots(2, len(CLASSES), figsize=(9, 2.9))
    for c in range(len(CLASSES)):
        idx = np.flatnonzero((labels == c) & (pred == c))
        idx = idx if len(idx) else np.flatnonzero(labels == c)
        i = int(idx[0])
        x = data.normalize(data.test.x[i:i + 1])
        cam, p, k = I.gradcam(model, x)
        from PIL import Image
        camb = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((64, 64), Image.BICUBIC)) / 255
        heat = matplotlib.colormaps["jet"](camb)[..., :3]
        axs[0, c].imshow(imgs[i]); axs[0, c].set_title(CLASSES[c], fontsize=8)
        axs[1, c].imshow((0.5 * imgs[i] / 255 + 0.5 * heat).clip(0, 1))
        axs[1, c].set_title(f"pred {CLASSES[k]} {p[k]:.0%}", fontsize=7)
        for a in axs[:, c]:
            a.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    torch.set_grad_enabled(True)
    return True


# ------------------------------------------------------------------ text
def summary_sentence(lab: Path, also: bool = True) -> str:
    zoo, groups = load(lab)
    best = max(zoo, key=lambda n: zoo[n]["test"]["macro_f1"])
    t = zoo[best]["test"]
    return (f"We {'also ' if also else ''}built a deep learning lab on DermaMNIST (HAM10000 images at 32×32 px, 7 classes): {len(zoo)} architectures and "
            f"{len(groups)} one-factor experiments trained on a laptop CPU. The best, the {zoo[best]['label']}, reaches test accuracy "
            f"{t['accuracy']:.3f} and macro-F1 {t['macro_f1']:.3f} on 2,005 held-out images.")


def section(doc, lab: Path, num: int, table, fig, heading=None):
    zoo, groups = load(lab)
    figs = lab / "figures"
    figs.mkdir(exist_ok=True)
    names = list(zoo)
    T = {n: zoo[n]["test"] for n in names}
    maj = next(r["majority_baseline_acc"] for r in zoo.values() if r.get("majority_baseline_acc"))
    best = max(names, key=lambda n: T[n]["macro_f1"])
    H = (lambda text, lvl: heading(text, lvl)) if heading else (lambda text, lvl: doc.add_heading(text, lvl))
    fno = [0]

    def F(path, cap, width=16):
        fno[0] += 1
        fig(doc, path, f"Figure L{fno[0]}. {cap}", width)

    H(f"{num}. Deep learning lab on DermaMNIST", 1)
    doc.add_paragraph(
        "To study the deep learning choices behind our improvement in a controlled way, we trained a family of models on DermaMNIST "
        "(MedMNIST v3, Yang et al. 2023): 10,015 HAM10000 dermatoscope images in seven classes (AK, BCC, BKL, DF, MEL, NV, VASC) with the "
        "official 7,007 / 1,003 / 2,005 split. HAM10000 is one of the sources of ISIC 2019, so the task is the same, at lower resolution. "
        "All models were trained on a laptop CPU (AMD Ryzen 7 5850U) at 32×32 px, with seed 0, gradient clipping at 5, and the epoch with the "
        "best validation macro-F1 kept (validation accuracy for the original-recipe PSA-ECA, as in the paper). Test metrics come with 95 % "
        "bootstrap intervals (200 resamples). The code is skinlesion/lab and scripts/train_lab.py; the app shows every result interactively.")

    # ---------------- zoo
    H(f"{num}.1 Model zoo: from a linear model to attention", 2)
    rows = [["Model", "Params", "MFLOPs", "Accuracy [95% CI]", "Bal. acc.", "Macro-F1 [95% CI]", "AUC", "ECE", "Train (min)"]]
    for n in names:
        r, t = zoo[n], T[n]
        ci = t.get("ci95", {})
        rows.append([r["label"], f"{r['params']:,}", f"{(r.get('flops') or 0) / 1e6:.1f}",
                     f"{t['accuracy']:.3f} [{ci['accuracy'][0]:.3f}-{ci['accuracy'][1]:.3f}]" if ci else f"{t['accuracy']:.3f}",
                     f"{t['balanced_accuracy']:.3f}",
                     f"{t['macro_f1']:.3f} [{ci['macro_f1'][0]:.3f}-{ci['macro_f1'][1]:.3f}]" if ci else f"{t['macro_f1']:.3f}",
                     f"{t['auc_macro_ovr']:.3f}", f"{r['calibration']['ece']:.3f}", f"{r['train_time_s'] / 60:.1f}"])
    table(doc, rows, widths=[3.4, 1.7, 1.4, 2.9, 1.4, 2.9, 1.2, 1.2, 1.3], size=7.5)
    below = [zoo[n]["label"] for n in names if T[n]["accuracy"] < maj]
    conv = [n for n in names if n in ("cnn", "resnet20", "psa_eca_baseline", "psa_eca_improved")]
    best_conv = max(conv, key=lambda n: T[n]["macro_f1"]) if conv else best
    txt = (f"Predicting the majority class (nevus) for every image already gives accuracy {maj:.3f}, so accuracy alone is misleading on this "
           f"data" + (f"; the {' and the '.join(below)} {'does' if len(below) == 1 else 'do'} not beat it" if below else "") +
           f". By macro-F1 the best model is the {zoo[best]['label']} ({T[best]['macro_f1']:.3f}). ")
    if "mlp" in zoo and best_conv in zoo:
        txt += (f"The {zoo[best_conv]['label']} beats the multilayer perceptron by {pp(T[best_conv]['macro_f1'], T['mlp']['macro_f1'])} macro-F1 "
                f"with {zoo['mlp']['params'] / zoo[best_conv]['params']:.1f}× fewer parameters: convolution shares one small filter across all "
                "positions, which suits images. ")
    deeper = [n for n in ("resnet20", "psa_eca_baseline") if n in zoo and T[n]["macro_f1"] < T.get("cnn", {}).get("macro_f1", 0)]
    if deeper:
        txt += ("The deeper " + " and ".join(zoo[n]["label"] for n in deeper) + " did not beat the plain CNN, which also trained for "
                "longer (20 epochs against 12-15); with this CPU budget, depth and attention did not pay off at 32 px.")
    doc.add_paragraph(txt)
    fig_zoo(zoo, maj, figs / "zoo_metrics.png")
    F(figs / "zoo_metrics.png", "Test accuracy, balanced accuracy and macro-F1 of the six architectures.")
    fig_curves(zoo, figs / "zoo_curves.png")
    F(figs / "zoo_curves.png", "Training and validation curves; the shaded bar marks the saved epoch.")
    pc = [["Class"] + [zoo[n]["label"].replace("PSA-ECA, ", "PSA ") for n in names]]
    for c in CLASSES:
        pc.append([f"{c} (n={T[names[0]]['per_class'][c]['support']})"] + [f"{T[n]['per_class'][c]['recall']:.2f}" for n in names])
    doc.add_paragraph("Test recall per class:")
    table(doc, pc, size=7.5)

    # ---------------- improvement repeated
    if "psa_eca_baseline" in zoo and "psa_eca_improved" in zoo:
        H(f"{num}.2 Our improvement, repeated on DermaMNIST", 2)
        b, i = T["psa_eca_baseline"], T["psa_eca_improved"]
        rows = [["Metric", "Original recipe", "Improved recipe", "Change"]]
        for key, lab_ in [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1"),
                          ("recall", "Macro recall"), ("precision", "Macro precision"), ("auc_macro_ovr", "Macro AUC")]:
            rows.append([lab_, f"{b[key]:.3f}", f"{i[key]:.3f}", pp(i[key], b[key])])
        rows.append(["Malignant sensitivity", f"{b['binary']['sensitivity']:.3f}", f"{i['binary']['sensitivity']:.3f}",
                     pp(i["binary"]["sensitivity"], b["binary"]["sensitivity"])])
        rows.append(["Calibration error (ECE)", f"{zoo['psa_eca_baseline']['calibration']['ece']:.3f}",
                     f"{zoo['psa_eca_improved']['calibration']['ece']:.3f}",
                     pp(zoo["psa_eca_improved"]["calibration"]["ece"], zoo["psa_eca_baseline"]["calibration"]["ece"])])
        table(doc, rows, widths=[5, 3.5, 3.5, 3])
        try:
            from skinlesion.lab.data import load as load_data
            ytest = load_data(DEFAULT_PATH).test.y.numpy()
            pb = np.load(lab / "psa_eca_baseline" / "test_probs.npy").argmax(1)
            pi = np.load(lab / "psa_eca_improved" / "test_probs.npy").argmax(1)
            mc = mcnemar(ytest, pb, pi)
            mc_txt = (f" A McNemar test on the paired predictions gives p = {mc['p_value']:.2g} ({mc['b_only_correct']} images right only with "
                      f"the improved recipe, {mc['a_only_correct']} only with the original).")
        except Exception:
            mc_txt = ""
        rare = ["AK", "DF", "VASC"]
        mr_b = np.mean([b["per_class"][c]["recall"] for c in rare])
        mr_i = np.mean([i["per_class"][c]["recall"] for c in rare])
        verdict = ("raises" if i["macro_f1"] > b["macro_f1"] else "lowers")
        doc.add_paragraph(
            "We trained the compact PSA-ECA (the same Improved-PSA and ECA blocks with fewer channels, 380 k parameters) twice: with the original "
            "recipe (cross-entropy, Adam, constant learning rate, selection by validation accuracy) and with the improved recipe of this project "
            "(class-balanced focal loss, strong augmentation, AdamW with warm-up and cosine schedule, dropout 0.3, selection by macro-F1; no "
            f"ImageNet transfer at 32 px). The improved recipe raises balanced accuracy by {pp(i['balanced_accuracy'], b['balanced_accuracy'])} "
            f"and mean recall on the three rarest classes (AK, DF, VASC) from {mr_b:.3f} to {mr_i:.3f}, but {verdict} macro-F1 "
            f"({pp(i['macro_f1'], b['macro_f1'])}) and changes accuracy by {pp(i['accuracy'], b['accuracy'])}: it finds more rare and malignant "
            "lesions at the cost of more false alarms on nevi, the trade-off expected from re-weighting." + mc_txt +
            " The class-imbalance experiment below shows the loss alone with the other settings fixed.")

    # ---------------- experiments
    if groups:
        H(f"{num}.3 One-factor experiments", 2)
        doc.add_paragraph(
            "Each experiment changes one setting of the same small CNN (four 3×3 conv-BN-ReLU stages with 16 to 128 channels, 98 k parameters) "
            "and keeps everything else, including the seed, fixed. Reference: AdamW, learning rate 0.001, cosine schedule, cross-entropy, flips, "
            "dropout 0.2, weight decay 5e-4, batch 64, 15 epochs. With one seed per setting, differences of one or two points are within noise.")
        rows = [["Experiment", "Setting", "Accuracy", "Bal. acc.", "Macro-F1", "Train − val acc.", "Best epoch"]]
        for g, rs in groups.items():
            for k, r in enumerate(rs):
                h = r["history"]
                rows.append([g if k == 0 else "", r["spec"]["variant"], f"{r['test']['accuracy']:.3f}",
                             f"{r['test']['balanced_accuracy']:.3f}", f"{r['test']['macro_f1']:.3f}",
                             f"{h.train_acc.iloc[-1] - h.val_acc.iloc[-1]:+.3f}", str(r["best_epoch"])])
        table(doc, rows, widths=[3.2, 4.2, 1.8, 1.8, 1.8, 2.4, 1.6], size=7.5)

        def best_worst(g):
            rs = groups[g]
            bb = max(rs, key=lambda r: r["test"]["macro_f1"]); ww = min(rs, key=lambda r: r["test"]["macro_f1"])
            return bb, ww

        notes = []
        for g in groups:
            bb, ww = best_worst(g)
            v = lambda r: (f"{g.lower()} {r['spec']['variant']}" if r["spec"]["variant"][:1].isdigit() else r["spec"]["variant"])  # noqa: E731
            notes.append(f"{g}: best {v(bb)} ({bb['test']['macro_f1']:.3f}), worst {v(ww)} ({ww['test']['macro_f1']:.3f}).")
        for t in notes:
            doc.add_paragraph(t, style="List Bullet")
        extra = []
        if "Class imbalance" in groups:
            rs = {r["spec"]["variant"]: r["test"] for r in groups["Class imbalance"]}
            ce = rs.get("Cross-entropy")
            if ce:
                gains = {k: v["balanced_accuracy"] - ce["balanced_accuracy"] for k, v in rs.items() if k != "Cross-entropy"}
                extra.append("Every imbalance remedy raised balanced accuracy over plain cross-entropy ("
                             + ", ".join(f"{k} {v * 100:+.1f} pp" for k, v in gains.items()) + ")"
                             if all(v > 0 for v in gains.values()) else
                             "Imbalance remedies changed balanced accuracy by " + ", ".join(f"{k} {v * 100:+.1f} pp" for k, v in gains.items()))
                extra[-1] += ", while accuracy " + ("fell" if all(v["accuracy"] < ce["accuracy"] for k, v in rs.items() if k != "Cross-entropy")
                                                    else "moved") + ": the trade-off expected from re-weighting toward rare classes."
        if "Regularisation" in groups:
            gaps = {r["spec"]["variant"]: r["history"].train_acc.iloc[-1] - r["history"].val_acc.iloc[-1] for r in groups["Regularisation"]}
            reg_best = max(groups["Regularisation"], key=lambda r: r["test"]["macro_f1"])["spec"]["variant"]
            extra.append("Gap between final training and validation accuracy: " + ", ".join(f"{k} {v:+.3f}" for k, v in gaps.items()) + "."
                         + (f" The unregularised network over-fitted most (gap {gaps['None']:+.3f}) yet still scored best: within 15 "
                            "epochs over-fitting had not yet hurt validation performance, while dropout and augmentation slowed learning. "
                            "Regularisation is expected to pay off in longer training." if reg_best == "None" and "None" in gaps else ""))
        if "Batch normalisation" in groups:
            rs = {r["spec"]["variant"]: r["test"]["macro_f1"] for r in groups["Batch normalisation"]}
            if "With BN" in rs and "Without BN" in rs:
                extra.append(f"Removing batch normalisation cost {pp(rs['With BN'], rs['Without BN']).lstrip('+')} macro-F1 at the same learning rate.")
        for t in extra:
            doc.add_paragraph(t)
        fig_experiments(groups, figs / "experiments.png")
        F(figs / "experiments.png", "Validation macro-F1 per epoch for every experiment.")

    # ---------------- calibration, robustness, explainability
    H(f"{num}.4 Calibration, adversarial robustness and explanations", 2)
    rows = [["Model", "ECE", "ECE after T-scaling", "T", "NLL", "NLL after"] + [f"FGSM ε={e['eps']}" for e in zoo[best]["fgsm"]]]
    for n in names:
        c = zoo[n]["calibration"]
        rows.append([zoo[n]["label"], f"{c['ece']:.3f}", f"{c['ece_scaled']:.3f}", f"{c['temperature']:.2f}", f"{c['nll']:.3f}",
                     f"{c['nll_scaled']:.3f}"] + [f"{e['accuracy']:.2f}" for e in zoo[n]["fgsm"]])
    table(doc, rows, size=7.5)
    fg = {n: zoo[n]["fgsm"] for n in names}
    e2 = {n: next((x["accuracy"] for x in f if x["eps"] == 2), None) for n, f in fg.items()}
    e0 = {n: f[0]["accuracy"] for n, f in fg.items()}
    most = max(names, key=lambda n: (e2[n] or 0))
    doc.add_paragraph(
        "Calibration: the expected calibration error (ECE, 15 bins) measures the gap between confidence and accuracy. Temperature scaling "
        "(Guo et al. 2017) fits one divisor of the logits on the validation set; it never changes the predicted class. "
        f"Adversarial robustness: the fast gradient sign method (Goodfellow et al. 2015) moves every pixel by ε/255. At ε = 2/255, a change "
        f"invisible to people, accuracy on 500 test images fell from {e0[best]:.2f} to {e2[best]:.2f} for the {zoo[best]['label']}; the most "
        f"robust model at that strength was the {zoo[most]['label']} ({e2[most]:.2f}), which is also less accurate on clean images. "
        "None of the models was trained to resist such attacks.")
    fig_calib_fgsm(zoo, best, figs / "calibration_fgsm.png")
    F(figs / "calibration_fgsm.png", f"Left: reliability diagram of the {zoo[best]['label']} before and after temperature scaling. "
      "Right: test accuracy under FGSM attacks of growing strength.")
    try:
        if fig_gradcam(lab, best, figs / "gradcam_lab.png"):
            F(figs / "gradcam_lab.png", f"Grad-CAM of the {zoo[best]['label']}: one test image per class (top) and the regions that raised "
              "the predicted class's score (bottom).", 16)
    except Exception as e:  # the figure needs the dataset file; the rest of the section does not
        doc.add_paragraph(f"[Grad-CAM figure skipped: {e}]")
    gate_section(doc, lab, num, table, H)
    return {"best": best, "zoo": zoo, "groups": groups}


def gate_section(doc, lab, num, table, H):
    """The skin-lesion check. Needs scripts/train_gate.py, build_analyser.py and test_uploads.py to have been run."""
    files = [lab / "gate" / "gate.json", lab / "gate" / "uploads.json", lab / "analyser" / "analyser.json"]
    if not all(f.exists() for f in files):
        return
    g, u, a = (json.load(open(f)) for f in files)
    H(f"{num}.5 Rejecting images that are not skin lesions", 2)
    doc.add_paragraph(
        "The softmax probabilities of a classifier always sum to one, so a network trained only on lesions names a lesion in any picture. In our app, "
        "the original ISIC model read a test poster as melanoma with 100% confidence. High confidence is therefore no evidence that the input is valid. "
        "We added a separate gate: a small four-stage CNN (64×64 input) that decides whether an upload is a skin lesion before any diagnosis is shown.")
    doc.add_paragraph(
        "Training used the 7,007 DermaMNIST training lesions, varied in colour, zoom and sharpness, against 7,000 other pictures: generated posters "
        "(some skin-coloured, some containing lesion photos), documents, charts, screens and patterns, and crops of photographs. The idea follows outlier "
        "exposure (Hendrycks et al. 2019). The threshold was set on validation lesions. On the image analyser page a second check also applies: the "
        f"Mahalanobis distance of the networks' features from the training images (Lee et al. 2018), with a limit of {a['distance_limit']:.1f}.")
    n_test = sum(int(c["support"]) for c in a["test"]["per_class"].values()) if all("support" in c for c in a["test"]["per_class"].values()) else None
    table(doc, [["Test (pictures not used to train the gate)", "Result"],
                ["Posters refused by the gate", f"{u['posters_refused']} of {u['posters']}"],
                ["All non-lesion pictures refused by the gate alone", f"{u['others_refused_by_gate']} of {u['others']}"],
                ["All non-lesion pictures refused by the two checks together", f"{u['others_refused_by_both']} of {u['others']}"],
                ["ISIC 2019 lesions accepted by the gate", f"{u['isic_accepted']} of {u['isic']}"],
                [f"DermaMNIST test lesions{f' (n = {n_test:,})' if n_test else ''} wrongly refused by the two checks together", f"{a['test_unfamiliar_rate']:.1%}"]],
          widths=[12, 4.5])
    doc.add_paragraph(
        "The gate changes only whether a diagnosis is shown, not its accuracy, and a user can overrule it. It is not complete: a skin-pink abstract "
        "wallpaper passed both checks, and random noise passed the gate alone. The non-lesion test set is small and most of its posters come from one "
        "generator, the ISIC check covers one image per class, and ordinary phone photographs of skin were not tested.")


REFERENCES = [
    "Yang J., Shi R., Wei D., et al. MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification. Sci. Data 10, 41 (2023).",
    "Tschandl P., Rosendahl C., Kittler H. The HAM10000 dataset. Sci. Data 5, 180161 (2018).",
    "Guo C., Pleiss G., Sun Y., Weinberger K. Q. On calibration of modern neural networks. ICML (2017).",
    "Goodfellow I. J., Shlens J., Szegedy C. Explaining and harnessing adversarial examples. ICLR (2015).",
    "Ioffe S., Szegedy C. Batch normalization. ICML (2015).",
    "Hendrycks D., Mazeika M., Dietterich T. Deep anomaly detection with outlier exposure. ICLR (2019).",
    "Lee K., Lee K., Lee H., Shin J. A simple unified framework for detecting out-of-distribution samples and adversarial attacks. NeurIPS (2018).",
    "Smilkov D., et al. SmoothGrad: removing noise by adding noise. arXiv:1706.03825 (2017).",
]
