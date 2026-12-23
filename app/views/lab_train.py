"""Train a model yourself: pick the architecture and hyper-parameters, watch the curves update epoch by epoch."""
from __future__ import annotations

import io
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from plotly.subplots import make_subplots

from lab_common import CLASS_NAMES, CLASSES, VARIANT_COLORS, data_ready, dataset, missing_data_note
from skinlesion.lab.data import Derma, Split
from skinlesion.lab.models import ARCH_LABEL
from skinlesion.lab.train import RunSpec, train
from ui import EOSIN, FONT_DISPLAY, GRAPHITE, HEMA, PLOT_CFG, html, plot_style

html("""<div class="mast slim"><div><h1>Train a model</h1>
<p>Choose an architecture and the training settings, press <b>Train</b>, and watch the loss and accuracy curves grow
epoch by epoch. Everything runs on this computer's CPU; a small CNN on 3,000 images takes about a minute.</p></div></div>""")

if not data_ready():
    missing_data_note()
    st.stop()
data = dataset()
st.session_state.setdefault("my_runs", [])

SPEED = {"softmax": "seconds", "mlp": "about 10 s per epoch", "cnn": "5 to 15 s per epoch", "resnet20": "about a minute per epoch"}
with st.form("cfg"):
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.markdown("**Network**")
        arch = st.selectbox("Architecture", ["cnn", "mlp", "softmax", "resnet20"], format_func=ARCH_LABEL.get,
                            help="The PSA-ECA network is too slow to train interactively on a CPU; its results are in the Model zoo.")
        width = st.select_slider("CNN width (channels in the first layer)", [8, 16, 32], value=16)
        bn = st.toggle("Batch normalisation", True)
        dropout = st.slider("Dropout", 0.0, 0.7, 0.2, 0.05)
    with c2:
        st.markdown("**Optimisation**")
        opt = st.selectbox("Optimiser", ["adamw", "adam", "momentum", "sgd", "rmsprop"],
                           format_func={"adamw": "AdamW", "adam": "Adam", "momentum": "SGD + momentum", "sgd": "SGD",
                                        "rmsprop": "RMSprop"}.get)
        lr = st.select_slider("Learning rate", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1], value=1e-3, format_func=lambda v: f"{v:g}")
        sched = st.selectbox("Schedule", ["cosine", "constant", "step"],
                             format_func={"cosine": "Cosine annealing", "constant": "Constant", "step": "Step decay (x0.1 at 50 % and 75 %)"}.get)
        wd = st.select_slider("Weight decay", [0.0, 1e-4, 5e-4, 1e-3, 1e-2], value=5e-4, format_func=lambda v: f"{v:g}")
    with c3:
        st.markdown("**Data**")
        n_train = st.select_slider("Training images", [1000, 2000, 3000, 5000, 7007], value=3000)
        aug = st.selectbox("Augmentation", ["flip", "none", "strong"],
                           format_func={"none": "None", "flip": "Flips", "strong": "Rotation, zoom, flips, brightness"}.get)
        sampler = st.selectbox("Sampling", ["shuffle", "balanced"], format_func={"shuffle": "Shuffle", "balanced": "Class-balanced"}.get)
        loss = st.selectbox("Loss", ["ce", "wce", "focal"], format_func={"ce": "Cross-entropy", "wce": "Weighted cross-entropy",
                                                                        "focal": "Class-balanced focal loss"}.get)
    with c4:
        st.markdown("**Run**")
        epochs = st.slider("Epochs", 1, 20, 8)
        bs = st.select_slider("Batch size", [16, 32, 64, 128, 256], value=64)
        seed = st.number_input("Random seed", 0, 9999, 0)
        name = st.text_input("Name this run", f"Run {len(st.session_state.my_runs) + 1}")
    go_ = st.form_submit_button("Train", type="primary", width="stretch")
st.caption(f"Expected speed for this architecture: {SPEED.get(arch, '')} with 3,000 images. Changing any setting on the page "
           "while a run is going stops it.")

if go_:
    spec = RunSpec(name=name, arch=arch, title=name, group="playground", width=width, epochs=epochs, batch_size=bs, optimizer=opt, lr=lr,
                   weight_decay=wd, scheduler=sched, loss=loss, sampler=sampler, aug=aug, dropout=dropout, bn=bn, seed=int(seed),
                   size=data.train.x.shape[-1])
    g = torch.Generator().manual_seed(int(seed))
    idx = torch.randperm(len(data.train.y), generator=g)[:n_train]
    sub = Derma(Split(data.train.x[idx], data.train.y[idx]), data.val, data.test, data.mean, data.std)
    st.markdown(f"### Training {name}")
    bar = st.progress(0.0, text="Starting")
    with st.container(key="live"):
        chart = st.empty()
    rows = []

    def draw(h: pd.DataFrame, final=False):
        fig = make_subplots(rows=1, cols=3, subplot_titles=["Loss", "Accuracy", "Validation macro-F1"], horizontal_spacing=0.07)
        fig.add_scatter(x=h.epoch, y=h.train_loss, name="training", line=dict(color=GRAPHITE, dash="dot", width=2), row=1, col=1)
        fig.add_scatter(x=h.epoch, y=h.val_loss, name="validation", line=dict(color=HEMA, width=3), row=1, col=1)
        fig.add_scatter(x=h.epoch, y=h.train_acc, showlegend=False, line=dict(color=GRAPHITE, dash="dot", width=2), row=1, col=2)
        fig.add_scatter(x=h.epoch, y=h.val_acc, showlegend=False, line=dict(color=HEMA, width=3), row=1, col=2)
        fig.add_scatter(x=h.epoch, y=h.val_macro_f1, showlegend=False, line=dict(color=EOSIN, width=3), mode="lines+markers", row=1, col=3)
        plot_style(fig, 320)
        fig.update_xaxes(range=[0.8, epochs + 0.2], dtick=1 if epochs <= 10 else 2)
        fig.update_annotations(font=dict(family=FONT_DISPLAY, size=15))
        fig.update_layout(margin_t=46)
        chart.plotly_chart(fig, width="stretch", config=PLOT_CFG, key=f"live_{len(h)}_{final}")

    def on_epoch(row):
        rows.append(row)
        bar.progress(row["epoch"] / epochs, text=f"Epoch {row['epoch']} of {epochs}: validation accuracy {row['val_acc']:.3f}, "
                                                  f"macro-F1 {row['val_macro_f1']:.3f} ({row['epoch_time_s']:.1f} s)")
        draw(pd.DataFrame(rows))

    t0 = time.time()
    res = train(spec, sub, None, on_epoch=on_epoch, full_eval=True, log=lambda *_: None)
    bar.progress(1.0, text=f"Finished in {time.time() - t0:.0f} s. Saved epoch {res['best_epoch']}.")
    buf = io.BytesIO()
    torch.save({"spec": spec.to_dict(), "state_dict": res["model"].state_dict(), "mean": data.mean, "std": data.std,
                "classes": CLASSES}, buf)
    st.session_state.my_runs.append({"name": name, "spec": spec.to_dict(), "n_train": n_train, "test": res["test"],
                                     "history": pd.DataFrame(res["history"]), "best_epoch": res["best_epoch"],
                                     "time": res["train_time_s"], "params": res["params"], "ece": res["calibration"]["ece"],
                                     "weights": buf.getvalue()})

runs = st.session_state.my_runs
if runs:
    last = runs[-1]
    t = last["test"]
    html(f"""<p class="lede" style="font-size:1.35rem">{last['name']} on the 2,005 test images: accuracy {t['accuracy']:.3f},
balanced accuracy {t['balanced_accuracy']:.3f}, macro-F1 {t['macro_f1']:.3f}, macro AUC {t['auc_macro_ovr']:.3f}.</p>""")
    a, b = st.columns([1, 1.2], gap="large")
    with a:
        cm = np.array(t["confusion_matrix"], float)
        cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        fig = go.Figure(go.Heatmap(z=cmn, x=CLASSES, y=CLASSES, colorscale=[[0, "#FFFFFF"], [0.35, "#D9CCEB"], [1, HEMA]], zmin=0,
                                   zmax=1, showscale=False, xgap=2, ygap=2, customdata=cm.astype(int),
                                   text=[[f"{v:.2f}" if v >= 0.05 else "" for v in rv] for rv in cmn], texttemplate="%{text}",
                                   hovertemplate="true %{y}, predicted %{x}: %{customdata} images<extra></extra>"))
        plot_style(fig, 380, yaxis=dict(autorange="reversed", title="true class"), xaxis=dict(title="predicted class"))
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
    with b:
        pc = t["per_class"]
        fig = go.Figure(go.Bar(x=[pc[c]["recall"] for c in CLASSES], y=[f"{CLASS_NAMES[c]} ({c})" for c in CLASSES], orientation="h",
                               marker_color=[EOSIN if pc[c]["recall"] == 0 else HEMA for c in CLASSES], marker_line_width=0,
                               hovertemplate="%{y}: recall %{x:.3f}<extra></extra>"))
        plot_style(fig, 380, xaxis=dict(range=[0, 1], title="recall on test images"), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
    d1, d2 = st.columns(2)
    d1.download_button("Download the trained weights (.pt)", last["weights"], f"{last['name'].replace(' ', '_')}.pt", width="stretch")
    d2.download_button("Download the epoch log (.csv)", last["history"].to_csv(index=False).encode(),
                       f"{last['name'].replace(' ', '_')}_history.csv", "text/csv", width="stretch")

if len(runs) >= 1:
    st.markdown("### Your runs in this session")
    OPT = {"adamw": "AdamW", "adam": "Adam", "momentum": "SGD + momentum", "sgd": "SGD", "rmsprop": "RMSprop"}
    LOSS = {"ce": "Cross-entropy", "wce": "Weighted CE", "focal": "CB focal"}
    AUG = {"none": "None", "flip": "Flips", "strong": "Strong"}
    tbl = pd.DataFrame([{"Run": r["name"], "Model": ARCH_LABEL[r["spec"]["arch"]], "Optimiser": OPT[r["spec"]["optimizer"]],
                         "Learning rate": r["spec"]["lr"], "Loss": LOSS[r["spec"]["loss"]], "Augmentation": AUG[r["spec"]["aug"]],
                         "Images": r["n_train"], "Epochs": r["spec"]["epochs"], "Accuracy": r["test"]["accuracy"],
                         "Balanced accuracy": r["test"]["balanced_accuracy"], "Macro-F1": r["test"]["macro_f1"],
                         "Seconds": r["time"]} for r in runs])
    pcol = st.column_config.ProgressColumn
    st.dataframe(tbl, hide_index=True, width="stretch", column_config={
        **{k: pcol(format="%.3f", min_value=0, max_value=1) for k in ["Accuracy", "Balanced accuracy", "Macro-F1"]},
        "Learning rate": st.column_config.NumberColumn(format="%g"), "Seconds": st.column_config.NumberColumn(format="%.0f")})
    if len(runs) >= 2:
        fig = go.Figure()
        for k, r in enumerate(runs):
            h = r["history"]
            fig.add_scatter(x=h.epoch, y=h.val_macro_f1, name=r["name"], mode="lines+markers",
                            line=dict(color=VARIANT_COLORS[k % len(VARIANT_COLORS)], width=2.5))
        plot_style(fig, 340, xaxis_title="epoch", yaxis_title="validation macro-F1")
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
    if st.button("Clear my runs"):
        st.session_state.my_runs = []
        st.rerun()
else:
    st.caption("Tip: train once with plain cross-entropy, then again with class-balanced focal loss, and compare the recall of "
               "the rare classes.")
