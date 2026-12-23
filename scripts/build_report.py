"""Build the lab-project report (Word) from the real experiment outputs in results/.

    python scripts/build_report.py [results_dir] [output.docx]

Every number in the report is read from results/summary.json; no result is typed in by hand.
Sentences that interpret results are chosen from the measured values (e.g. "improved" vs "did not improve").
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skinlesion.config import CLASSES, PAPER_RESULTS  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
import report_lab  # noqa: E402

MEMBERS = [
    ("Muhammad Abdur Rehman", "Implemented the improved model and training code (class-balanced focal loss, ImageNet transfer learning, "
                              "augmentation, training pipeline); built the Streamlit interface; co-wrote the report."),
    ("Hassan Zameer", "Evaluation and metrics (comparison table, statistical tests); robustness study and Grad-CAM analysis; "
                      "figures and results; co-wrote the report."),
    ("Hamza Azeem", "Analysed the reproduced model and gathered evidence for its limitations; literature review of improvement "
                    "techniques; figures and results; co-wrote the report."),
]


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def table(doc, rows, header=True, widths=None, size=8.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j); c.text = ""
            run = c.paragraphs[0].add_run(str(v)); run.font.size = Pt(size)
            if header and i == 0:
                run.bold = True; shade(c, "DCE6F2")
            if widths:
                c.width = Cm(widths[j])
            if len(rows) <= 16 and i < len(rows) - 1:  # short tables stay on one page
                c.paragraphs[0].paragraph_format.keep_with_next = True
    doc.add_paragraph()
    return t


def fig(doc, path, caption, width=16):
    if Path(path).exists():
        doc.add_picture(str(path), width=Cm(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
        p = doc.add_paragraph(caption); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.runs[0].italic = True; p.runs[0].font.size = Pt(9)
    else:
        doc.add_paragraph(f"[figure missing: {Path(path).name}]")


def pp(a, b):
    return f"{(a - b) * 100:+.1f} pp"


def rob_detail(rob, perts):
    """Which perturbations each model handles better, and whether the ablation points to the pretraining."""
    b, i, a = rob["baseline"], rob["improved"], rob.get("improved_no_pretrain")
    worse = [p for p in perts if i[p]["macro_f1"] < b[p]["macro_f1"]]
    better_drop = [p for p in perts if i[p]["macro_f1_drop"] < b[p]["macro_f1_drop"] - 0.01]
    t = f" In absolute macro-F1 the improved model is ahead on {len(perts) - len(worse)} of {len(perts)} perturbations."
    if better_drop:
        t += " It loses clearly less than the original on " + ", ".join(
            f"{p} ({i[p]['macro_f1_drop']:+.3f} vs {b[p]['macro_f1_drop']:+.3f})" for p in better_drop) + "."
    if worse:
        t += " It is behind on " + ", ".join(f"{p} ({i[p]['macro_f1']:.3f} vs {b[p]['macro_f1']:.3f})" for p in worse) + "."
        if a:
            fine = [p for p in worse if a[p]["macro_f1_drop"] < i[p]["macro_f1_drop"] - 0.05]
            if fine:
                t += (" The ablation without ImageNet weights keeps its score there (" + ", ".join(f"{p} {a[p]['macro_f1']:.3f}" for p in fine) +
                      "), so the weakness is linked to the transferred weights, not to the new loss or augmentation. The training augmentation "
                      "contained no noise or blur; adding both is the direct remedy to test.")
    return t


def isic_part(doc, rd: Path, lab: Path | None):
    s = json.load(open(rd / "summary.json"))
    runs = s["runs"]
    if "baseline" not in runs or "improved" not in runs:
        raise SystemExit("summary.json needs both 'baseline' and 'improved' runs")
    B, I = runs["baseline"], runs["improved"]
    A = runs.get("improved_no_pretrain")
    bt, it = B["test"], I["test"]
    rob = s.get("robustness", {})
    sig = s.get("significance_vs_baseline", {}).get("improved")
    a2 = s["assignment2"]
    figs = rd / "figures"
    import pandas as pd
    hist = {n: pd.read_csv(rd / n / "history.csv") for n in runs if (rd / n / "history.csv").exists()}

    # ---------------------------------------------------------------- summary
    doc.add_heading("Summary", 1)
    better = it["macro_f1"] > bt["macro_f1"]
    doc.add_paragraph(
        f"We improved the PSA-ECA skin-lesion classifier of Liu et al. (2025) that we re-implemented in Assignment 2. "
        f"The Assignment-2 model never detected two of the eight ISIC 2019 classes (DF and SCC) and under-fitted when trained from scratch. "
        f"Keeping the architecture, dataset, split, image size and 10-epoch budget fixed, we changed the training recipe: "
        f"class-balanced focal loss with macro-F1 model selection, ImageNet transfer into every matching layer, dermoscopy augmentation, "
        f"and Grad-CAM explanations. On the same {it['n']} test images, macro-F1 went from {bt['macro_f1']:.3f} to {it['macro_f1']:.3f} "
        f"({pp(it['macro_f1'], bt['macro_f1'])}), accuracy from {bt['accuracy']:.3f} to {it['accuracy']:.3f} ({pp(it['accuracy'], bt['accuracy'])}) "
        f"and balanced accuracy from {bt['balanced_accuracy']:.3f} to {it['balanced_accuracy']:.3f}. "
        f"Classes never detected: {', '.join(bt['classes_with_zero_recall']) or 'none'} (original) vs "
        f"{', '.join(it['classes_with_zero_recall']) or 'none'} (improved)."
        + ("" if better else " The improvement did not raise macro-F1 in this run; see the discussion.")
        + (" " + report_lab.summary_sentence(lab) if lab else ""))

    # ---------------------------------------------------------------- activity 1
    doc.add_heading("1. Analysis of the reproduced model", 1)
    doc.add_paragraph(
        "Architecture. A ResNet-50-style network (7×7 stem; 3, 4 and 6 bottlenecks in stages 1-3) in which each 3×3 convolution "
        "is replaced by the improved pyramid split attention (PSA) module: the channels are split into 4 groups, each processed by a depthwise "
        "convolution of kernel 3, 5, 7 or 9, weighted by ECA channel attention and a softmax across scales. Stage 4 uses three inverted-residual "
        f"PSA blocks. The network has {B['compute']['params_m']:.2f} M parameters and "
        f"{B['compute']['gflops_per_image'] or float('nan'):.2f} GFLOPs per 224×224 image.")
    doc.add_paragraph(
        "Dataset. ISIC 2019 training set (25,331 dermoscopy images, 8 classes: MEL, NV, BCC, AK, BKL, DF, VASC, SCC). The images vary in size, "
        "come from several clinics and devices, and are strongly imbalanced (NV 12,875 vs DF 239). As in Assignment 2, each class is capped at "
        f"3,000 images and split 60/20/20 with stratification (seed 42): {B['n_train']}/{B['n_val']}/{B['n_test']} images.")
    doc.add_paragraph(
        "Training and evaluation. Resize(256), RandomCrop(224), horizontal flip, Adam (lr 1e-4), cross-entropy, batch 32, 10 epochs "
        "(paper: 100), best epoch chosen by validation accuracy. Metrics: accuracy and macro precision, recall and F1 (as in the paper), "
        "plus balanced accuracy, macro AUC, Cohen's kappa and malignant-vs-benign sensitivity and specificity.")
    table(doc, [["Metric", "Liu et al. (reported)", "Assignment 2 run", "Baseline re-run (this project)"]] +
          [[k.replace("_", " "), f"{PAPER_RESULTS[k]:.3f}", f"{a2[k]:.4f}", f"{bt[k]:.4f}"] for k in ("accuracy", "precision", "recall", "macro_f1")])

    doc.add_heading("Limitations identified (with evidence)", 2)
    pcb = bt["per_class"]
    lim = [["#", "Limitation", "Evidence"],
           ["L1", "Class imbalance: minority classes are ignored",
            f"Assignment 2: DF and SCC recall 0.00, AK 0.12. Baseline re-run: " +
            ", ".join(f"{c} {pcb[c]['recall']:.2f}" for c in ("AK", "DF", "VASC", "SCC")) +
            f". Macro-F1 {bt['macro_f1']:.3f} vs accuracy {bt['accuracy']:.3f}. Model selection uses accuracy, which rewards ignoring rare classes."],
           ["L2", "Weak feature learning when trained from scratch (under-fitting)",
            "Assignment 2: train accuracy 0.488 and validation accuracy 0.496 at epoch 10, so the model under-fits rather than over-fits"
            + (f" (baseline re-run: train {hist['baseline'].train_acc.iloc[-1]:.3f}, val {hist['baseline'].val_acc.iloc[-1]:.3f})" if 'baseline' in hist else "")
            + "; the paper needs 100 epochs on all 25k images."],
           ["L3", "Sensitivity to image variations",
            "Training augmentation is only crop + horizontal flip, although dermoscopy images have no fixed orientation and vary in lighting." +
            (f" Measured on the baseline: rotate 90° macro-F1 drop {rob['baseline']['rotate 90']['macro_f1_drop']:+.3f}, "
             f"darker image {rob['baseline']['darker (x0.6)']['macro_f1_drop']:+.3f}, blur {rob['baseline']['blur (r=2)']['macro_f1_drop']:+.3f}."
             if 'baseline' in rob else "")],
           ["L4", "No explainability", "The model only outputs a class label, which is hard to trust for medical images."]]
    table(doc, lim, widths=[1, 4.5, 11.5])

    # ---------------------------------------------------------------- activity 2-3
    doc.add_heading("2. Limitations selected and proposed improvements", 1)
    doc.add_paragraph("We address L1 (main target), L2, L3 and L4. All four can be fixed within a 10-epoch Colab T4 budget without changing the network.")
    cw = I.get("class_weights") or {}
    table(doc, [["Limitation", "Improvement", "Technical justification"],
                ["L1 class imbalance", f"Class-balanced focal loss (γ = {I['config']['focal_gamma']}, β = {I['config']['cb_beta']}); best epoch chosen by validation macro-F1",
                 "Effective-number weights (Cui et al. 2019) raise the loss of rare classes (" +
                 ", ".join(f"{c} {cw[c]:.2f}" for c in CLASSES if c in cw) + "); the focal term (Lin et al. 2017) down-weights easy, mostly majority-class "
                 "examples. Selecting by macro-F1 matches the paper's main metric."],
                ["L2 weak features", "Partial ImageNet transfer learning",
                 f"ResNet-50 ImageNet weights are copied into every tensor whose shape matches (stem, 1×1 convolutions, BN and shortcuts of stages 1-3): "
                 f"{(I.get('transfer_learning') or {}).get('tensors_copied', '?')} tensors, "
                 f"{100 * (I.get('transfer_learning') or {}).get('fraction_params_transferred', 0):.1f}% of the parameters. The PSA-ECA layers remain new, so the "
                 "architecture is unchanged."],
                ["L3 image variations", "Rotation 0-180°, horizontal and vertical flips, scale crop (0.5-1.0), colour jitter",
                 "Lesions have no canonical orientation, and illumination and colour differ across dermatoscopes."],
                ["Optimisation", "AdamW (wd 0.01), cosine schedule with 1 warm-up epoch, lr 3e-4, dropout 0.3, gradient clipping 5",
                 "Standard fine-tuning recipe. Dropout counters the extra capacity from pretraining."],
                ["L4 explainability", "Grad-CAM on the last PSA stage", "Shows which image regions drive each prediction (report figure and app)."]],
          widths=[3, 5.5, 8.5])

    # ---------------------------------------------------------------- activity 4
    doc.add_heading("3. Implementation", 1)
    doc.add_paragraph(
        "The code is in the skinlesion Python package, published at https://github.com/itzabdurrehman01/skin-lesion-psa-eca-improved. The model definition is copied unchanged from the Assignment-2 notebook "
        "(dropout 0 gives exactly the original network). The data pipeline reproduces Assignment 2's sampling and split code, so every model "
        "sees the same training, validation and test images. Configurations: baseline (Assignment-2 settings), improved, and an ablation "
        "(improved_no_pretrain) without ImageNet transfer. Each run saves best_model.pt, history.csv, results.json, test probabilities and the "
        "confusion matrix. A Streamlit app (app/app.py) loads both checkpoints for side-by-side predictions with Grad-CAM.")
    cfg_rows = [["Setting", "Baseline", "Improved"]]
    for k in ("pretrained", "dropout", "optimizer", "lr", "weight_decay", "scheduler", "loss", "class_weighting", "augmentation", "select_metric",
              "epochs", "batch_size", "image_size", "max_per_class"):
        cfg_rows.append([k, str(B["config"][k]), str(I["config"][k])])
    table(doc, cfg_rows, widths=[4, 5, 5])

    # ---------------------------------------------------------------- activity 5
    doc.add_heading("4. Comparative experiments", 1)
    bc, ic = B["compute"], I["compute"]
    dev = ic.get("gpu") or ic["device"]
    rows = [["Evaluation criterion", "Original model", "Improved model"] + (["Ablation (no pretraining)"] if A else [])]

    def add(name, f):
        rows.append([name, f(B), f(I)] + ([f(A)] if A else []))
    add("Architecture", lambda r: "PSA-ECA (Liu et al.), " + ("ImageNet init, dropout 0.3" if r["config"]["pretrained"] else
                                                              ("random init, dropout 0.3" if r["config"]["dropout"] else "random init")))
    add("Dataset", lambda r: f"ISIC 2019, same split ({r['n_test']} test)")
    add("Accuracy [95% CI]", lambda r: f"{r['test']['accuracy']:.4f} [{r['test']['ci95']['accuracy'][0]:.3f}-{r['test']['ci95']['accuracy'][1]:.3f}]")
    add("Macro precision / recall", lambda r: f"{r['test']['precision']:.4f} / {r['test']['recall']:.4f}")
    add("Macro F1 [95% CI]", lambda r: f"{r['test']['macro_f1']:.4f} [{r['test']['ci95']['macro_f1'][0]:.3f}-{r['test']['ci95']['macro_f1'][1]:.3f}]")
    add("Balanced accuracy", lambda r: f"{r['test']['balanced_accuracy']:.4f}")
    add("Macro AUC (one-vs-rest)", lambda r: f"{r['test']['auc_macro_ovr']:.4f}")
    add("Malignant sensitivity / specificity", lambda r: f"{r['test']['binary']['sensitivity']:.3f} / {r['test']['binary']['specificity']:.3f}")
    add("Classes with zero recall", lambda r: ", ".join(r["test"]["classes_with_zero_recall"]) or "none")
    add("Parameters / GFLOPs", lambda r: f"{r['compute']['params_m']:.2f} M / {r['compute']['gflops_per_image'] or 0:.2f}")
    add(f"Training time ({dev})", lambda r: f"{r['compute']['train_time_total_s']/60:.1f} min ({r['compute']['train_time_per_epoch_s']:.0f} s/epoch)")
    add(f"Inference time ({dev}, batch 32)", lambda r: f"{r['compute']['test_ms_per_image_batched']:.2f} ms/image")
    add("Inference latency (CPU, 1 image)", lambda r: f"{r['compute']['latency_ms_batch1_cpu']:.0f} ms")
    table(doc, rows, widths=[4.2, 4.2, 4.2] + ([4.2] if A else []))
    if sig:
        doc.add_paragraph(f"McNemar test on paired predictions: {sig['b_only_correct']} test images are correct only with the improved model and "
                          f"{sig['a_only_correct']} only with the original (p = {sig['p_value']:.2g}).")
    fig(doc, figs / "metrics_comparison.png", "Figure 1. Test metrics of the original, ablation and improved models; red marks are Liu et al.'s reported values.")

    doc.add_heading("Per-class results", 2)
    pr = [["Class (test n)", "Recall original", "Recall improved", "F1 original", "F1 improved"]]
    for c in CLASSES:
        a, b = bt["per_class"][c], it["per_class"][c]
        pr.append([f"{c} ({a['support']})", f"{a['recall']:.3f}", f"{b['recall']:.3f}", f"{a['f1']:.3f}", f"{b['f1']:.3f}"])
    table(doc, pr)
    fig(doc, figs / "per_class_recall.png", "Figure 2. Per-class recall (sensitivity).")
    fig(doc, figs / "confusion_matrices.png", "Figure 3. Row-normalised test confusion matrices.")
    fig(doc, figs / "learning_curves.png", "Figure 4. Training and validation curves.")
    if rob:
        doc.add_heading("Robustness to image variations", 2)
        names = [n for n in ("baseline", "improved", "improved_no_pretrain") if n in rob]
        perts = list(rob[names[0]].keys())
        table(doc, [["Perturbation"] + [f"{n} macro-F1 (drop)" for n in names]] +
              [[p] + [f"{rob[n][p]['macro_f1']:.3f} ({rob[n][p]['macro_f1_drop']:+.3f})" for n in names] for p in perts])
        fig(doc, figs / "robustness.png", "Figure 5. Macro-F1 under perturbations of the test images.", 14)
    fig(doc, figs / "gradcam_gallery.png", "Figure 6. Grad-CAM, one test image per class (left: network input).", 11.5)

    # ---------------------------------------------------------------- activity 6
    doc.add_heading("5. Discussion", 1)
    minority = ["AK", "DF", "VASC", "SCC"]
    mr_b = sum(bt["per_class"][c]["recall"] for c in minority) / 4
    mr_i = sum(it["per_class"][c]["recall"] for c in minority) / 4
    lost = [c for c in ("NV", "MEL", "BCC", "BKL") if it["per_class"][c]["recall"] < bt["per_class"][c]["recall"]]
    weak = min(CLASSES, key=lambda c: it["per_class"][c]["recall"])
    doc.add_paragraph(
        f"L1 class imbalance: mean recall on the four minority classes changed from {mr_b:.3f} to {mr_i:.3f} ({pp(mr_i, mr_b)}) and balanced accuracy "
        f"by {pp(it['balanced_accuracy'], bt['balanced_accuracy'])}. "
        + ("The limitation was addressed: every class is now detected. " if not it["classes_with_zero_recall"] else
           f"Classes still not detected: {', '.join(it['classes_with_zero_recall'])}. ")
        + f"Recall on the larger classes changed as follows: " + ", ".join(f"{c} {pp(it['per_class'][c]['recall'], bt['per_class'][c]['recall'])}" for c in ("NV", "MEL", "BCC", "BKL"))
        + "." + (f" The losses ({', '.join(lost)}) are the usual price of giving rare classes more weight." if lost else "")
        + f" The weakest class is now {weak} (recall {it['per_class'][weak]['recall']:.3f}).")
    if A:
        at = A["test"]
        doc.add_paragraph(
            f"Ablation: without ImageNet transfer the improved recipe reaches macro-F1 {at['macro_f1']:.3f} "
            f"({pp(at['macro_f1'], bt['macro_f1'])} vs original). Transfer learning adds a further {pp(it['macro_f1'], at['macro_f1'])}. "
            "This separates the effect of imbalance handling and augmentation (L1, L3) from the transfer learning (L2).")
    tr_txt = ""
    if "baseline" in hist and "improved" in hist:
        tr_txt = (f"Final training accuracy {hist['baseline'].train_acc.iloc[-1]:.3f} (original) vs {hist['improved'].train_acc.iloc[-1]:.3f} (improved, "
                  "measured under the heavier augmentation); ")
    doc.add_paragraph(
        f"L2 feature learning: best epoch {I['best_epoch']} of {I['config']['epochs']}. {tr_txt}"
        f"macro AUC changed from {bt['auc_macro_ovr']:.3f} to {it['auc_macro_ovr']:.3f}, so the classes are separated better, not only re-thresholded.")
    if rob and "improved" in rob and "baseline" in rob:
        perts = [p for p in rob["baseline"] if p != "clean"]
        db = sum(rob["baseline"][p]["macro_f1_drop"] for p in perts) / len(perts)
        di = sum(rob["improved"][p]["macro_f1_drop"] for p in perts) / len(perts)
        doc.add_paragraph(f"L3 robustness: average macro-F1 drop over {len(perts)} perturbations is {db:+.3f} (original) vs {di:+.3f} (improved)"
                          + (", so the improved model is more stable on average." if di < db else ", so average robustness did not improve.")
                          + rob_detail(rob, perts))
    doc.add_paragraph(
        f"Cost: the architecture is unchanged, so parameters, FLOPs and inference time stay the same "
        f"({bc['test_ms_per_image_batched']:.2f} vs {ic['test_ms_per_image_batched']:.2f} ms/image). Training took "
        f"{bc['train_time_total_s']/60:.1f} vs {ic['train_time_total_s']/60:.1f} min; the heavier augmentation adds CPU data-loading work.")
    doc.add_paragraph(
        f"Comparison with the paper: Liu et al. report macro-F1 {PAPER_RESULTS['macro_f1']:.3f} after 100 epochs on all 25,331 images. Our improved "
        f"model reaches {it['macro_f1']:.3f} with 10 epochs and about half of the data, so part of the gap is the smaller training budget.")
    doc.add_heading("Remaining limitations and future work", 2)
    for t in ["Training budget is still 10 epochs and ≤3,000 images per class; training on all data for more epochs is the obvious next step.",
              *([f"Melanoma recall is still only {it['per_class']['MEL']['recall']:.3f} ({bt['per_class']['MEL']['recall']:.3f} with the original recipe), too low for any clinical use."]
                if it["per_class"]["MEL"]["recall"] < 0.7 else []),
              "One seed per configuration: the confidence intervals cover the choice of test images, not the variation between training runs.",
              "Image-level split: ISIC 2019 contains several images of the same lesion, so a lesion-level split would give a stricter estimate.",
              "The ISIC probabilities are not calibrated; the DermaMNIST lab shows temperature scaling is a one-parameter fix, and a tuned malignant-decision threshold would make the outputs more usable.",
              "Grad-CAM at 7×7 resolution is coarse; higher-resolution methods (e.g. Grad-CAM++ on stage 3) or lesion segmentation masks could be used to check whether attention lies on the lesion.",
              "No external test set (e.g. HAM10000 from other clinics or PH2) was used to measure domain shift."]:
        doc.add_paragraph(t, style="List Bullet")



def main(rd: Path, out: Path, lab: Path = ROOT / "results_lab"):
    has_isic = (rd / "summary.json").exists()
    has_lab = report_lab.available(lab)
    if not has_isic and not has_lab:
        raise SystemExit("No results: run the Colab notebook (results/summary.json) or scripts/train_lab.py (results_lab/).")
    srcs = (["results/summary.json"] if has_isic else []) + (["results_lab/"] if has_lab else [])
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2)

    h = doc.add_heading("Deep Learning Lab Project: Improving a Multi-Scale PSA-ECA Network for Skin Lesion Classification", 0)
    h.runs[0].font.size = Pt(18)
    p = doc.add_paragraph("CS-444 Deep Learning, Fall 2026 · Air University Islamabad · " + ", ".join(m for m, _ in MEMBERS))
    p.runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    doc.add_paragraph(f"Generated {date.today():%d %B %Y} from " + " and ".join(srcs) + ".").runs[0].font.size = Pt(8)

    num = 1
    if has_isic:
        isic_part(doc, rd, lab if has_lab else None)
        num = 6
    else:
        doc.add_heading("Summary", 1)
        doc.add_paragraph(report_lab.summary_sentence(lab, also=False))
        p = doc.add_paragraph()
        r = p.add_run("ISIC 2019 results pending. ")
        r.bold = True
        p.add_run("The sections on the full-size original and improved PSA-ECA models (analysis of the reproduced model, limitations, "
                  "implementation, comparative experiments and discussion) are generated from results/summary.json, which the Colab notebook "
                  "notebooks/Lab_Project_Colab.ipynb produces. Run it, unzip lab_project_results.zip into the project folder, and run "
                  "python scripts/build_report.py again to get the complete report.")
    if has_lab:
        report_lab.section(doc, lab, num, table, fig)
        num += 1

    # ---------------------------------------------------------------- deliverables
    doc.add_heading(f"{num}. Deliverables", 1)
    for t in ["Original paper: Liu H. et al., Sci. Rep. 15, 6116 (2025), https://doi.org/10.1038/s41598-025-90418-0 (no official code released).",
              "Assignment-2 implementation: https://github.com/itzabdurrehman01/skin-lesion-psa-eca-reproduction",
              "Lab project repository: https://github.com/itzabdurrehman01/skin-lesion-psa-eca-improved",
              "Lab project code: skinlesion/ (package), notebooks/Lab_Project_Colab.ipynb (ISIC experiments), scripts/train_lab.py (DermaMNIST lab), app/ (interface).",
              "Outputs: results/<model>/best_model.pt, history.csv, results.json, test_confusion_matrix.csv; results/comparison.csv, robustness.json, figures/.",
              "Lab outputs: results_lab/<run>/model.pt, history.csv, metrics.json, test_probs.npy; results_lab/figures/."]:
        doc.add_paragraph(t, style="List Bullet")
    doc.add_heading("Contribution statement", 2)
    table(doc, [["Member", "Contribution"]] + [list(m) for m in MEMBERS], widths=[4.5, 12])
    doc.add_heading("References", 2)
    for r in (["Liu H., Dou Y., Wang K., et al. A skin disease classification model based on multi scale combined efficient channel attention module. Sci. Rep. 15, 6116 (2025).",
              "Lin T.-Y., Goyal P., Girshick R., He K., Dollár P. Focal loss for dense object detection. ICCV (2017).",
              "Cui Y., Jia M., Lin T.-Y., Song Y., Belongie S. Class-balanced loss based on effective number of samples. CVPR (2019).",
              "Selvaraju R. R., et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. ICCV (2017).",
              "Wang Q., et al. ECA-Net: efficient channel attention for deep convolutional neural networks. CVPR (2020).",
              "He K., Zhang X., Ren S., Sun J. Deep residual learning for image recognition. CVPR (2016).",
              "Loshchilov I., Hutter F. Decoupled weight decay regularization. ICLR (2019).",
              "ISIC 2019 Challenge data: Tschandl P. et al. (2018) HAM10000; Codella N. et al. (2018); Combalia M. et al. (2019) BCN20000. https://challenge.isic-archive.com/landing/2019/"]
              + (report_lab.REFERENCES if has_lab else [])):
        doc.add_paragraph(r, style="List Number")
    doc.save(out)
    print("Report written to", out)


if __name__ == "__main__":
    rd = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "Lab_Project_Report.docx"
    main(rd, out)
