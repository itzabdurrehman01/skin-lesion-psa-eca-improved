"""Model zoo: six networks of rising capacity trained on the same DermaMNIST images."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from lab_common import (CLASS_NAMES, CLASSES, ZOO_COLOR, data_ready, label_of, missing_data_note, missing_runs_note,
                        zoo_runs)
from nav import view_of
from ui import EOSIN, FONT_DISPLAY, GRAPHITE, HEMA, INK, PLOT_CFG, RULE, dumbbells, html, plot_style

html("""<div class="mast slim"><div><h1>Model zoo</h1>
<p>Six networks, from a linear classifier to the paper's attention network, trained on the same
<b>DermaMNIST</b> dermatoscope images (HAM10000, 7 classes) on this laptop's CPU, and tested on the same 2,005 held-out images.</p></div></div>""")

if not data_ready():
    missing_data_note()
    st.stop()
runs = zoo_runs()
if not runs:
    missing_runs_note()
    st.stop()

names = list(runs)
view = view_of("zoo")
T = {n: runs[n]["test"] for n in names}
maj = next((r.get("majority_baseline_acc") for r in runs.values() if r.get("majority_baseline_acc")), 0.67)
best = max(names, key=lambda n: T[n]["macro_f1"])
top_acc = max(names, key=lambda n: T[n]["accuracy"])
below = [label_of(runs[n]) for n in names if T[n]["accuracy"] < maj]
below_txt = (f" The {' and the '.join(below)} {'does' if len(below) == 1 else 'do'} not even beat that." if below else "")

# ------------------------------------------------------------------ leaderboard
if view == "board":
    html(f"""<p class="lede">Always answering “melanocytic nevus” would already score {maj:.1%} accuracy.{below_txt} Judged by
    macro-F1, which weighs all seven classes equally, the best is the {label_of(runs[best])} at {T[best]['macro_f1']:.3f}.</p>""")
    rows = []
    for n in names:
        r, t = runs[n], T[n]
        rows.append({"Model": label_of(r), "Parameters": r["params"], "MFLOPs": (r.get("flops") or 0) / 1e6,
                     "Accuracy": t["accuracy"], "Balanced accuracy": t["balanced_accuracy"], "Macro-F1": t["macro_f1"],
                     "Macro AUC": t["auc_macro_ovr"], "Calibration error": r.get("calibration", {}).get("ece", np.nan),
                     "Epochs (best)": f"{r['epochs_run']} ({r['best_epoch']})", "Training (min)": r["train_time_s"] / 60,
                     "ms per image": r.get("latency_ms", np.nan)})
    df = pd.DataFrame(rows)
    pc = st.column_config.ProgressColumn
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        "Parameters": st.column_config.NumberColumn(format="compact"),
        "MFLOPs": st.column_config.NumberColumn(format="%.1f"),
        "Accuracy": pc(format="%.3f", min_value=0, max_value=1), "Balanced accuracy": pc(format="%.3f", min_value=0, max_value=1),
        "Macro-F1": pc(format="%.3f", min_value=0, max_value=1), "Macro AUC": pc(format="%.3f", min_value=0, max_value=1),
        "Calibration error": st.column_config.NumberColumn(format="%.3f", help="Expected calibration error; lower is better"),
        "Training (min)": st.column_config.NumberColumn(format="%.1f"), "ms per image": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Each model is the epoch with the best validation score. Macro AUC averages one-vs-rest ROC areas. "
               "95 % bootstrap intervals for the best model: accuracy "
               f"{T[best]['ci95']['accuracy'][0]:.3f} to {T[best]['ci95']['accuracy'][1]:.3f}, macro-F1 "
               f"{T[best]['ci95']['macro_f1'][0]:.3f} to {T[best]['ci95']['macro_f1'][1]:.3f}." if "ci95" in T[best] else "")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### Accuracy against fairer measures")
        fig = go.Figure()
        for key, lab, col in [("accuracy", "Accuracy", GRAPHITE), ("balanced_accuracy", "Balanced accuracy", EOSIN), ("macro_f1", "Macro-F1", HEMA)]:
            fig.add_bar(name=lab, y=[label_of(runs[n]) for n in names], x=[T[n][key] for n in names], orientation="h",
                        marker_color=col, marker_line_width=0, hovertemplate="%{y}: %{x:.3f}<extra>" + lab + "</extra>")
        fig.add_vline(x=maj, line=dict(color=INK, dash="dot", width=1.5))
        fig.add_annotation(x=maj, y=1.02, yref="paper", text="always “nevus”", showarrow=False, font=dict(size=11), xanchor="left")
        plot_style(fig, 120 + 62 * len(names), barmode="group", bargap=0.25, xaxis=dict(range=[0, 1]), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
    with c2:
        st.markdown("### Size against skill")
        fig = go.Figure()
        for n in names:
            r = runs[n]
            fig.add_scatter(x=[r["params"]], y=[T[n]["macro_f1"]], mode="markers", name=label_of(r),
                            marker=dict(size=12 + 26 * (r["train_time_s"] / max(x["train_time_s"] for x in runs.values())) ** 0.5,
                                        color=ZOO_COLOR.get(n, INK), line=dict(width=2, color="white")),
                            hovertemplate=f"{label_of(r)}<br>%{{x:,}} parameters<br>macro-F1 %{{y:.3f}}<br>"
                                          f"{r['train_time_s'] / 60:.1f} min training<extra></extra>")
        lp = np.log10([runs[n]["params"] for n in names])
        plot_style(fig, 120 + 62 * len(names), xaxis=dict(type="log", title="parameters (log scale)", range=[lp.min() - 0.5, lp.max() + 0.5]),
                   yaxis=dict(title="test macro-F1", range=[0, max(T[n]["macro_f1"] for n in names) * 1.25]))
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
        st.caption("Circle area grows with training time. Convolutional networks reuse the same small filters at every position, "
                   "so they need far fewer parameters than the fully connected MLP.")

# ------------------------------------------------------------------ learning curves
if view == "curves":
    st.markdown("### Learning curves")
    metric = st.radio("Show", ["loss", "acc", "macro_f1"], horizontal=True,
                      format_func={"loss": "Loss", "acc": "Accuracy", "macro_f1": "Validation macro-F1 and balanced accuracy"}.get)
    cols = 3
    rows_n = -(-len(names) // cols)
    fig = make_subplots(rows=rows_n, cols=cols, subplot_titles=[label_of(runs[n]) for n in names], horizontal_spacing=0.06,
                        vertical_spacing=0.16, shared_yaxes=True)
    for k, n in enumerate(names):
        h = runs[n]["history"]
        rr, cc = k // cols + 1, k % cols + 1
        col = ZOO_COLOR.get(n, INK)
        if metric == "macro_f1":
            pairs = [("val_macro_f1", "validation macro-F1", "solid"), ("val_balanced_acc", "validation balanced accuracy", "dot")]
        else:
            pairs = [(f"train_{metric}", "training", "dot"), (f"val_{metric}", "validation", "solid")]
        for col_name, lab, dash in pairs:
            fig.add_scatter(x=h.epoch, y=h[col_name], name=lab, legendgroup=lab, showlegend=k == 0, row=rr, col=cc,
                            line=dict(color=col if dash == "solid" else GRAPHITE, width=2.5 if dash == "solid" else 1.6, dash=dash),
                            hovertemplate=f"epoch %{{x}}: %{{y:.3f}}<extra>{lab}</extra>")
        be = runs[n]["best_epoch"]
        fig.add_vline(x=be, line=dict(color=RULE, width=6), row=rr, col=cc, layer="below")
    plot_style(fig, 300 * rows_n)
    fig.update_annotations(font=dict(family=FONT_DISPLAY, size=15))
    fig.update_layout(margin_t=46)
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
    st.caption("The shaded bar marks the saved epoch. When training loss keeps falling while validation loss rises, the model "
               "has started to memorise the training images (over-fitting). Validation loss is always cross-entropy; the improved "
               "PSA-ECA trains on focal loss, which is smaller by design, so compare its two loss lines by shape, not height.")

# ------------------------------------------------------------------ per class
if view == "classes":
    st.markdown("### Which classes each model can find")
    z = np.array([[T[n]["per_class"][c]["recall"] for c in CLASSES] for n in names])
    sup = [T[names[0]]["per_class"][c]["support"] for c in CLASSES]
    fig = go.Figure(go.Heatmap(z=z, x=[f"{c}<br><span style='font-size:11px'>n={s}</span>" for c, s in zip(CLASSES, sup)],
                               y=[label_of(runs[n]) for n in names], colorscale=[[0, "#FFFFFF"], [0.35, "#D9CCEB"], [1, HEMA]],
                               zmin=0, zmax=1, xgap=3, ygap=3, text=[[f"{v:.2f}" for v in r] for r in z], texttemplate="%{text}",
                               colorbar=dict(title="recall", thickness=10),
                               hovertemplate="%{y}<br>%{x}: recall %{z:.3f}<extra></extra>"))
    plot_style(fig, 90 + 46 * len(names), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
    st.caption("Recall is the share of each class's test images the model labels correctly. " +
               ", ".join(f"{c} = {CLASS_NAMES[c].lower()}" for c in CLASSES) + ".")

# ------------------------------------------------------------------ the project's improvement on this data
if view == "recipe":
    if "psa_eca_baseline" in runs and "psa_eca_improved" in runs:
        st.markdown("### Our improvement, repeated on DermaMNIST")
        b, i = T["psa_eca_baseline"], T["psa_eca_improved"]
        html(f"""<p style="max-width:70ch">The same compact PSA-ECA network trained twice: once with the original recipe (cross-entropy, Adam,
    model picked by validation accuracy) and once with our improved recipe (class-balanced focal loss, strong augmentation,
    AdamW with a cosine schedule, model picked by validation macro-F1).</p>
    <div class="legend"><span style="--c:{GRAPHITE}">Original recipe</span><span style="--c:{HEMA}">Improved recipe</span>
    <span class="plain">Scale 0 to 1; change in percentage points</span></div>""")

        def getter(t):
            return lambda k: t["binary"]["sensitivity"] if k == "sens" else (t["binary"]["specificity"] if k == "spec" else t[k])
        html(dumbbells(getter(b), getter(i), [("accuracy", "Accuracy", None), ("balanced_accuracy", "Balanced accuracy", None),
                                              ("macro_f1", "Macro-F1", None), ("recall", "Macro recall", None),
                                              ("auc_macro_ovr", "Macro AUC", None), ("sens", "Malignant sensitivity", None)]))
        ups = [lab for k, lab in [("balanced_accuracy", "balanced accuracy"), ("recall", "macro recall")] if i[k] > b[k]]
        if i["binary"]["sensitivity"] > b["binary"]["sensitivity"]:
            ups.append("malignant sensitivity")
        downs = [lab for k, lab in [("accuracy", "accuracy"), ("macro_f1", "macro-F1")] if i[k] < b[k]]
        if ups and downs:
            st.markdown(f"The improved recipe trades {' and '.join(downs)} for higher {', '.join(ups[:-1]) + ' and ' + ups[-1] if len(ups) > 1 else ups[0]}: it finds more of the rare "
                        "and malignant cases, at the cost of more false alarms on common nevi. The full ISIC version also starts from ImageNet weights "
                        "and sees 224 px images, which this CPU version cannot use.")
        st.caption("Malignant sensitivity: the share of melanoma, basal cell carcinoma and actinic keratosis images "
                   "that the model puts in one of those three classes.")

# ------------------------------------------------------------------ one model in depth
if view == "depth":
    st.markdown("### One model in depth")
    pick = st.selectbox("Model", names, index=names.index(best), format_func=lambda n: label_of(runs[n]))
    r, t = runs[pick], T[pick]
    a, b_ = st.columns(2, gap="large")
    with a:
        cm = np.array(t["confusion_matrix"], float)
        cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        fig = go.Figure(go.Heatmap(z=cmn, x=CLASSES, y=CLASSES, colorscale=[[0, "#FFFFFF"], [0.35, "#D9CCEB"], [1, HEMA]], zmin=0, zmax=1,
                                   showscale=False, xgap=2, ygap=2, customdata=cm.astype(int),
                                   text=[[f"{v:.2f}" if v >= 0.05 else "" for v in rv] for rv in cmn], texttemplate="%{text}",
                                   hovertemplate="true %{y}, predicted %{x}: %{customdata} images<extra></extra>"))
        plot_style(fig, 400, yaxis=dict(autorange="reversed", title="true class"), xaxis=dict(title="predicted class"))
        fig.update_layout(margin=dict(t=52, l=18, r=22, b=16), title=dict(text="Confusion matrix", font=dict(family=FONT_DISPLAY, size=17), x=0, xref="paper"))
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
    with b_:
        cal = r.get("calibration")
        if cal:
            fig = go.Figure()
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=RULE, dash="dot"), name="perfect calibration")
            for key, lab, col in [("bins", f"as trained (ECE {cal['ece']:.3f})", EOSIN),
                                  ("bins_scaled", f"temperature {cal['temperature']:.2f} (ECE {cal['ece_scaled']:.3f})", HEMA)]:
                bb = cal[key]
                fig.add_scatter(x=[x["conf"] for x in bb], y=[x["acc"] for x in bb], mode="lines+markers", name=lab,
                                marker=dict(size=[6 + 14 * (x["n"] / max(y["n"] for y in bb)) ** 0.5 for x in bb], color=col),
                                line=dict(color=col, width=2), customdata=[x["n"] for x in bb],
                                hovertemplate="confidence %{x:.2f}: correct %{y:.2f} (%{customdata} images)<extra></extra>")
            plot_style(fig, 400, xaxis=dict(range=[0, 1], title="confidence of the prediction"),
                       yaxis=dict(range=[0, 1], title="share actually correct"))
            fig.update_layout(margin=dict(t=52, l=18, r=22, b=16), title=dict(text="Reliability diagram", font=dict(family=FONT_DISPLAY, size=17), x=0, xref="paper"))
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
            st.caption("Points below the diagonal mean over-confidence. Temperature scaling (Guo et al. 2017) divides the logits by one "
                       "number fitted on the validation set; it changes confidence but never the predicted class.")
    pcdf = pd.DataFrame([{"Class": f"{CLASS_NAMES[c]} ({c})", "Images": v["support"], "Precision": v["precision"], "Recall": v["recall"],
                          "F1": v["f1"], "Specificity": v["specificity"], "AUC": v["auc"]} for c, v in t["per_class"].items()])
    st.dataframe(pcdf, hide_index=True, width="stretch", column_config={
        k: st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1) for k in ["Precision", "Recall", "F1", "Specificity", "AUC"]})
    sp = r["spec"]
    OPT = {"adamw": "AdamW", "adam": "Adam", "sgd": "SGD", "momentum": "SGD with momentum", "rmsprop": "RMSprop"}
    LOSS = {"ce": "cross-entropy", "wce": "weighted cross-entropy", "focal": "class-balanced focal loss"}
    AUG = {"none": "no augmentation", "flip": "flips", "strong": "rotation, zoom, flips and brightness"}
    html(f"<p class='fine'>{sp.get('note', '')} Trained with {OPT[sp['optimizer']]} at learning rate {sp['lr']:g} ({sp['scheduler']} schedule), "
         f"{LOSS[sp['loss']]}, {AUG[sp['aug']]}, dropout {sp['dropout']}, batch {sp['batch_size']}, on {sp['size']}×{sp['size']} px images "
         f"for {r['epochs_run']} epochs; epoch {r['best_epoch']} was kept.</p>")

# ------------------------------------------------------------------ adversarial robustness
if view == "noise":
    if all(runs[n].get("fgsm") for n in names):
        st.markdown("### Fooled by invisible noise")
        fig = go.Figure()
        for n in names:
            f = runs[n]["fgsm"]
            fig.add_scatter(x=[x["eps"] for x in f], y=[x["accuracy"] for x in f], name=label_of(runs[n]), mode="lines+markers",
                            line=dict(color=ZOO_COLOR.get(n, INK), width=2.5), marker=dict(size=8))
        plot_style(fig, 380, xaxis=dict(title="attack strength ε (pixel steps out of 255)", tickvals=[0, 1, 2, 4, 8]),
                   yaxis=dict(title="test accuracy (first 500 images)", range=[0, 1]))
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
        st.caption("The fast gradient sign method (Goodfellow et al. 2015) nudges every pixel by ε in the direction that "
                   "raises the loss most. A change of 2/255 is invisible to people; compare how far each model falls. "
                   "Try it on single images on the Inside the network page.")
