"""Controlled experiments: each group changes one training choice of a small reference CNN and keeps everything else fixed."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lab_common import CLASSES, VARIANT_COLORS, data_ready, experiment_runs, missing_data_note, missing_runs_note
from nav import view_of
from ui import INK, PLOT_CFG, html, plot_style

INFO = {
    "Optimiser": ("Which optimiser learns fastest?",
                  "Plain SGD follows the raw gradient of each mini-batch. Momentum keeps a running average of past gradients, "
                  "so it rolls through flat regions and damps zig-zags. Adam scales every weight's step by its own gradient "
                  "history, and AdamW applies weight decay separately from that scaling (Loshchilov and Hutter 2019)."),
    "Learning rate": ("How big should each step be?",
                      "The learning rate is the most sensitive setting in deep learning. Too small and the network barely moves "
                      "in 15 epochs; too large and the loss jumps around or blows up."),
    "LR schedule": ("Should the step size shrink over time?",
                    "Large steps early explore; small steps late settle into a minimum. Step decay cuts the rate by ten at "
                    "fixed epochs, cosine annealing lowers it smoothly, and a constant rate never settles."),
    "Class imbalance": ("How do we stop the model ignoring rare classes?",
                        "Two in three training images are nevi and only 80 are dermatofibroma. Plain cross-entropy rewards "
                        "predicting the common class. Weighted cross-entropy scales each class's loss by inverse frequency, "
                        "class-balanced focal loss (Cui et al. 2019; Lin et al. 2017) also down-weights easy examples, and "
                        "balanced sampling shows every class equally often."),
    "Regularisation": ("How do we stop memorising?",
                       "Dropout switches off random units so no single feature is relied on, augmentation shows new rotations, "
                       "flips and brightness of each image every epoch, and weight decay keeps weights small. Watch the gap "
                       "between training and validation accuracy."),
    "Batch normalisation": ("What does batch normalisation buy?",
                            "Batch normalisation (Ioffe and Szegedy 2015) rescales each layer's activations to zero mean and unit "
                            "variance over the mini-batch, which keeps gradients well-sized and lets the network train faster."),
    "Batch size": ("How many images per update?",
                   "Small batches give noisy but frequent updates; large batches give smooth gradients but fewer steps per epoch "
                   "at the same learning rate."),
}

html("""<div class="mast slim"><div><h1>Experiments</h1>
<p>Each experiment changes <b>one</b> training choice of the same small CNN (four conv stages, 16 to 128 channels, AdamW,
learning rate 0.001, cosine schedule, cross-entropy, flips, dropout 0.2, 15 epochs) and keeps everything else, including the
random seed, fixed. Any difference comes from that one choice.</p></div></div>""")

if not data_ready():
    missing_data_note()
    st.stop()
groups = experiment_runs()
if not groups:
    missing_runs_note()
    st.stop()

SLUG = {"optimiser": "Optimiser", "rate": "Learning rate", "schedule": "LR schedule", "imbalance": "Class imbalance",
        "regularisation": "Regularisation", "batchnorm": "Batch normalisation", "batchsize": "Batch size"}
g = SLUG[view_of("experiments")]
if g not in groups:
    missing_runs_note()
    st.stop()
runs = groups[g]
q, text = INFO.get(g, (g, ""))
colors = {r["name"]: VARIANT_COLORS[k % len(VARIANT_COLORS)] for k, r in enumerate(runs)}
f1 = {r["name"]: r["test"]["macro_f1"] for r in runs}
bestr = max(runs, key=lambda r: f1[r["name"]])
worstr = min(runs, key=lambda r: f1[r["name"]])
def vname(r, cap=True):
    v = r["spec"]["variant"]
    if v[:1].isdigit():
        v = f"{g.lower()} {v}"
    return v[0].upper() + v[1:] if cap else v


html(f"""<h2 style="margin:18px 0 4px">{q}</h2><p style="max-width:72ch;color:var(--muted)">{text}</p>
<p class="lede" style="font-size:1.35rem">{vname(bestr)} reached the best test macro-F1, {f1[bestr['name']]:.3f};
{vname(worstr, False)} the lowest, {f1[worstr['name']]:.3f}.</p>""")

CURVES = {"val_macro_f1": "Validation macro-F1", "train_loss": "Training loss", "val_loss": "Validation loss",
          "gap": "Training minus validation accuracy", "grad_norm": "Gradient norm"}
c1, c2 = st.columns([1.6, 1], gap="large")
with c1:
    which = st.radio("Curve", list(CURVES), horizontal=True, format_func=CURVES.get,
                     index=3 if g == "Regularisation" else 0, key=f"curve_{g}")
    fig = go.Figure()
    for r in runs:
        h = r["history"]
        y = h.train_acc - h.val_acc if which == "gap" else h[which]
        fig.add_scatter(x=h.epoch, y=y, name=r["spec"]["variant"], mode="lines+markers", marker=dict(size=5),
                        line=dict(color=colors[r["name"]], width=2.5),
                        hovertemplate="epoch %{x}: %{y:.3f}<extra>" + r["spec"]["variant"] + "</extra>")
    if which == "gap":
        fig.add_hline(y=0, line=dict(color=INK, width=1, dash="dot"))
    plot_style(fig, 400, xaxis_title="epoch", yaxis_title=CURVES[which])
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
with c2:
    st.markdown("**On the test images**")
    fig = go.Figure()
    keys = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1")]
    for r in runs:
        fig.add_bar(name=r["spec"]["variant"], x=[lab for _, lab in keys], y=[r["test"][k] for k, _ in keys],
                    marker_color=colors[r["name"]], marker_line_width=0,
                    hovertemplate="%{x}: %{y:.3f}<extra>" + r["spec"]["variant"] + "</extra>")
    plot_style(fig, 400, barmode="group", bargap=0.22, yaxis=dict(range=[0, 1]))
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

if g == "Class imbalance":
    st.markdown("**Recall for each class**")
    fig = go.Figure()
    for r in runs:
        pc = r["test"]["per_class"]
        fig.add_bar(name=r["spec"]["variant"], x=[f"{c}<br><span style='font-size:11px'>n={pc[c]['support']}</span>" for c in CLASSES],
                    y=[pc[c]["recall"] for c in CLASSES], marker_color=colors[r["name"]], marker_line_width=0)
    plot_style(fig, 360, barmode="group", bargap=0.22, yaxis=dict(range=[0, 1]))
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

tbl = pd.DataFrame([{"Variant": r["spec"]["variant"], "Accuracy": r["test"]["accuracy"],
                     "Balanced accuracy": r["test"]["balanced_accuracy"], "Macro-F1": r["test"]["macro_f1"],
                     "Macro AUC": r["test"]["auc_macro_ovr"], "Final training accuracy": r["history"].train_acc.iloc[-1],
                     "Best epoch": r["best_epoch"], "Seconds per epoch": r["history"].epoch_time_s.mean(),
                     "Calibration error": r.get("calibration", {}).get("ece", np.nan)} for r in runs])
pc = st.column_config.ProgressColumn
st.dataframe(tbl, hide_index=True, width="stretch", column_config={
    **{k: pc(format="%.3f", min_value=0, max_value=1) for k in ["Accuracy", "Balanced accuracy", "Macro-F1", "Macro AUC",
                                                                "Final training accuracy"]},
    "Seconds per epoch": st.column_config.NumberColumn(format="%.1f"),
    "Calibration error": st.column_config.NumberColumn(format="%.3f")})
st.caption("One seed per setting, so differences of one or two points can be noise. The saved epoch is the one with the best "
           "validation macro-F1.")
