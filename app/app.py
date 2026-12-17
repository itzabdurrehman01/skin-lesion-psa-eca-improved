"""SkinLesion Lab - interface for the original (baseline) and improved PSA-ECA models.

    streamlit run app/app.py                     # reads ./results produced by the Colab notebook
    SKIN_RESULTS=path/to/results streamlit run app/app.py

Visual language: a dermatoscope lens and H&E-stain colours (hematoxylin violet, eosin pink) on slide-glass grey.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import sys
import time
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skinlesion.config import CLASS_NAMES, CLASSES, MALIGNANT, PAPER_RESULTS  # noqa: E402
from skinlesion.gradcam import explain, load_checkpoint, overlay  # noqa: E402

st.set_page_config(page_title="SkinLesion Lab", page_icon="◎", layout="wide")

# ------------------------------------------------------------------ design tokens
INK = "#24183A"          # hematoxylin, darkest
HEMA = "#553C9A"         # improved model
EOSIN = "#C2517D"        # highlights, paper reference, malignant
GRAPHITE = "#8C8798"     # original model
OCHRE = "#B98222"        # ablation
BENIGN = "#2F7A6E"
SLIDE = "#F3F2F7"        # background (slide glass)
RULE = "#DCD8E6"

LABEL = {"baseline": "Original model", "improved": "Improved model", "improved_no_pretrain": "Improved, no pretraining"}
COLOR = {"baseline": GRAPHITE, "improved_no_pretrain": OCHRE, "improved": HEMA}
ORDER = ["baseline", "improved", "improved_no_pretrain"]
FONT_BODY = "'Schibsted Grotesk', 'Segoe UI', system-ui, sans-serif"
FONT_DISPLAY = "'Young Serif', Georgia, serif"
PLOT_CFG = {"displayModeBar": False}
REPO_URL = "https://github.com/itzabdurrehman01/skin-lesion-psa-eca-improved"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Young+Serif&family=Schibsted+Grotesk:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap');
:root { --ink:#24183A; --hema:#553C9A; --eosin:#C2517D; --graphite:#8C8798; --ochre:#B98222; --benign:#2F7A6E;
        --slide:#F3F2F7; --rule:#DCD8E6; --muted:#6B6380; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button, .stApp td, .stApp th,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-baseweb="select"] div { font-family: 'Schibsted Grotesk', 'Segoe UI', system-ui, sans-serif; }
.stApp { color: var(--ink); }
.bars .n { font-variant-numeric: tabular-nums; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family: 'Young Serif', Georgia, serif; font-weight: 400; color: var(--ink); letter-spacing: 0; }
.block-container { padding-top: 2.2rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #ECE9F3; border-right: 1px solid var(--rule); }

/* masthead */
.mast { display: grid; grid-template-columns: 1fr auto; gap: 32px; align-items: center; padding: 8px 0 22px; border-bottom: 1px solid var(--rule); margin-bottom: 6px; }
.mast h1 { font-size: 3.1rem; line-height: 1.02; margin: 0 0 12px; padding: 0; }
.mast p { max-width: 62ch; margin: 0; font-size: 1.02rem; line-height: 1.55; color: var(--muted); }
.mast p b { color: var(--ink); font-weight: 600; }
.scope { width: 150px; height: 150px; }
.scope .ring { stroke-dasharray: 760; stroke-dashoffset: 760; animation: draw 1.6s cubic-bezier(.6,.1,.2,1) .2s forwards; }
.scope .ticks line { opacity: 0; animation: tick .3s ease-out forwards; }
.scope .core { transform-origin: 80px 80px; transform: scale(0); animation: bloom .9s cubic-bezier(.2,.8,.2,1) 1.3s forwards; }
@keyframes draw { to { stroke-dashoffset: 0; } }
@keyframes tick { to { opacity: 1; } }
@keyframes bloom { to { transform: scale(1); } }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 28px; border-bottom: 1px solid var(--rule); }
.stTabs [data-baseweb="tab"] { padding: 10px 0; font-size: 1rem; color: var(--muted); }
.stTabs [aria-selected="true"] { color: var(--ink); }
.stTabs [data-baseweb="tab-highlight"] { background: var(--eosin); height: 3px; }

/* analysis: the lens */
.reading { padding: 4px 0 8px; }
.reading .who { display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: .92rem; margin-bottom: 14px; }
.reading .who i { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.lens { position: relative; width: min(260px, 100%); aspect-ratio: 1; margin: 0 0 18px; border-radius: 50%; outline: none; cursor: crosshair; }
.lens img { position: absolute; inset: 9%; width: 82%; height: 82%; border-radius: 50%; object-fit: cover; }
.lens .cam { clip-path: circle(75% at 50% 50%); animation: reveal 1.3s cubic-bezier(.2,.7,.2,1) .2s both; transition: opacity .3s ease; }
.lens:hover .cam, .lens:focus-visible .cam { opacity: 0; }
.lens:focus-visible { box-shadow: 0 0 0 3px var(--hema); }
.lens svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
@keyframes reveal { from { clip-path: circle(0% at 50% 50%); } }
.dx { font-family: 'Young Serif', Georgia, serif; font-size: 1.75rem; line-height: 1.15; margin: 0 0 6px; }
.dx small { font-family: 'Schibsted Grotesk', sans-serif; font-size: .95rem; color: var(--muted); margin-left: 6px; }
.conf { font-size: .98rem; margin-bottom: 4px; }
.verdict { font-weight: 600; }
.verdict.ok { color: var(--benign); } .verdict.no { color: var(--eosin); }
.group { display: inline-block; padding: 1px 9px; border-radius: 3px; font-size: .84rem; font-weight: 600; }
.group.m { background: #F6DDE7; color: #8E2A52; } .group.b { background: #DCEDEA; color: #215A51; }
.fine { color: var(--muted); font-size: .85rem; }
.bars { margin-top: 16px; display: grid; grid-template-columns: 46px 1fr 52px; gap: 6px 10px; align-items: center; font-size: .88rem; }
.bars .t { height: 8px; background: #E6E2EE; border-radius: 4px; overflow: hidden; }
.bars .t i { display: block; height: 100%; width: calc(var(--p) * 100%); background: #B9B2C9; border-radius: 4px; animation: grow .8s cubic-bezier(.2,.7,.2,1) both; animation-delay: calc(var(--k) * 45ms + .3s); }
.bars .top .t i { background: var(--c); }
.bars .top { font-weight: 700; }
.bars .n { text-align: right; color: var(--muted); }
@keyframes grow { from { width: 0; } }
.waiting { display: flex; gap: 28px; align-items: center; color: var(--muted); padding: 10px 0; }
.waiting p { max-width: 34ch; font-size: 1.02rem; line-height: 1.5; margin: 0; }

/* comparison: dumbbells */
.stApp p.lede, .lede { font-family: 'Young Serif', Georgia, serif; font-size: 1.65rem; line-height: 1.3; max-width: 34em; margin: 10px 0 22px; }
.db { display: grid; grid-template-columns: 170px 1fr 150px; gap: 14px 18px; align-items: center; margin: 6px 0 10px; }
.db .lab { font-size: .95rem; }
.db .tr { position: relative; height: 22px; }
.db .tr::before { content: ""; position: absolute; left: 0; right: 0; top: 10px; height: 2px; background: var(--rule); }
.db .seg { position: absolute; top: 9px; height: 4px; border-radius: 2px; background: var(--hema); opacity: .35; transform-origin: var(--o) 50%; animation: stretch .9s cubic-bezier(.2,.7,.2,1) .25s both; }
.db .dot { position: absolute; top: 4px; width: 14px; height: 14px; margin-left: -7px; border-radius: 50%; }
.db .dot.b { background: var(--graphite); left: calc(var(--b) * 100%); }
.db .dot.i { background: var(--hema); left: calc(var(--i) * 100%); animation: slide .9s cubic-bezier(.2,.7,.2,1) .25s both; box-shadow: 0 0 0 3px var(--slide); }
.db .ref { position: absolute; top: 0; width: 2px; height: 22px; background: var(--eosin); left: calc(var(--r) * 100%); }
.db .val { font-size: .92rem; }
.db .val b { color: var(--hema); }
.db .val .up { color: var(--benign); } .db .val .down { color: var(--eosin); }
@keyframes slide { from { left: calc(var(--b) * 100%); } }
@keyframes stretch { from { transform: scaleX(0); } }
.legend { display: flex; gap: 22px; flex-wrap: wrap; font-size: .88rem; color: var(--muted); margin: 0 0 8px; }
.legend span::before { content: ""; display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 7px; vertical-align: -1px; background: var(--c); }
.legend span.ref::before { width: 2px; height: 13px; border-radius: 0; }
.legend span.plain::before { display: none; }
.note-box { border-left: 3px solid var(--eosin); padding: 10px 16px; background: #FBF7FA; max-width: 70ch; }

@media (max-width: 760px) {
  .mast { grid-template-columns: 1fr; } .scope { display: none; } .mast h1 { font-size: 2.3rem; }
  .db { grid-template-columns: 110px 1fr; } .db .val { grid-column: 2; margin-top: -8px; }
}
@media (prefers-reduced-motion: reduce) {
  .stApp *, .stApp *::before { animation: none !important; transition: none !important; }
  .scope .ring { stroke-dashoffset: 0; } .scope .ticks line { opacity: 1; } .scope .core { transform: none; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ small html builders
def html(s: str):
    """Render HTML. Lines are joined so Markdown never turns indentation into code blocks."""
    st.markdown(" ".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


def data_uri(img: Image.Image, fmt="JPEG") -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, fmt, quality=90)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def tick_ring(size=160, r_out=76, animated=False) -> str:
    """Dermatoscope scale ring: 60 ticks, every fifth one longer."""
    c = size / 2
    ticks = []
    for k in range(60):
        a = 2 * math.pi * k / 60 - math.pi / 2
        long = k % 5 == 0
        r1, r2 = r_out - (9 if long else 4), r_out
        delay = f' style="animation-delay:{0.35 + k * 0.018:.3f}s"' if animated else ""
        ticks.append(f'<line x1="{c + r1 * math.cos(a):.1f}" y1="{c + r1 * math.sin(a):.1f}" x2="{c + r2 * math.cos(a):.1f}" '
                     f'y2="{c + r2 * math.sin(a):.1f}" stroke="{INK}" stroke-width="{1.4 if long else .8}"{delay}/>')
    ring_cls = ' class="ring"' if animated else ""
    return (f'<circle{ring_cls} cx="{c}" cy="{c}" r="{r_out + 3}" fill="none" stroke="{INK}" stroke-width="2"/>'
            f'<g class="ticks">{"".join(ticks)}</g>')


SCOPE = (f'<svg class="scope" viewBox="0 0 160 160" aria-hidden="true">{tick_ring(animated=True)}'
         f'<g class="core"><circle cx="80" cy="80" r="58" fill="#E9D3DE"/><circle cx="74" cy="84" r="27" fill="#8B5E86"/>'
         f'<circle cx="86" cy="76" r="13" fill="#553C9A" opacity=".85"/><circle cx="64" cy="70" r="5" fill="#C2517D"/></g></svg>')


def lens(view: Image.Image, cam_img: Image.Image, label: str) -> str:
    return (f'<div class="lens" tabindex="0" role="img" aria-label="{escape(label)}">'
            f'<img src="{data_uri(view)}" alt=""><img class="cam" src="{data_uri(cam_img)}" alt="">'
            f'<svg viewBox="0 0 160 160">{tick_ring()}</svg></div>')


def plot_style(fig, height=380, **kw):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT_BODY, color=INK, size=13), margin=dict(t=16, l=4, r=4, b=4),
                      legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=12)),
                      hoverlabel=dict(font_family=FONT_BODY, bgcolor="white"), **kw)
    fig.update_xaxes(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE)
    fig.update_yaxes(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE)
    return fig


# ------------------------------------------------------------------ data loading
def results_dir() -> Path:
    return Path(st.session_state.get("results_dir") or os.environ.get("SKIN_RESULTS") or ROOT / "results")


@st.cache_data(show_spinner=False)
def load_summary(path: str, mtime: float):
    return json.load(open(path))


@st.cache_data(show_spinner=False)
def load_history(path: str, mtime: float):
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Loading the model")
def get_model(path: str, mtime: float):
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return load_checkpoint(path, "cpu")


def available_models(rd: Path) -> dict:
    found = {p.parent.name: p for p in rd.glob("*/best_model.pt")}
    return {n: found[n] for n in sorted(found, key=lambda n: ORDER.index(n) if n in ORDER else 99)}


# ------------------------------------------------------------------ sidebar
rd_default = str(results_dir())
with st.sidebar:
    st.markdown("### Settings")
    st.session_state["results_dir"] = st.text_input("Results folder", rd_default)
    rd = results_dir()
    models = available_models(rd)
    if models:
        html("<p class='fine' style='margin:6px 0 4px'>Trained models in this folder</p>" + "".join(
            f"<div style='display:flex;gap:8px;align-items:center;margin:4px 0'><i style='width:9px;height:9px;border-radius:50%;"
            f"background:{COLOR.get(n, INK)};display:inline-block'></i>{LABEL.get(n, n)}"
            f"<span class='fine' style='margin-left:auto'>{p.stat().st_size / 2**20:.0f} MB</span></div>" for n, p in models.items()))
    else:
        html("<p class='fine'>No trained models in this folder yet.</p>")
    cam_alpha = st.slider("Heatmap strength", 0.0, 0.9, 0.5, 0.05)
    st.divider()
    st.markdown(f"[Source code on GitHub]({REPO_URL})")
    st.caption("A research and teaching prototype trained on ISIC 2019. It is not a medical device and must not be used "
               "for diagnosis. Show any skin lesion that worries you to a dermatologist.")

html(f"""<div class="mast"><div><h1>SkinLesion Lab</h1>
<p>Two versions of the multi-scale PSA-ECA network by Liu et al. (2025), trained on the same <b>ISIC 2019</b> dermoscopy images.
Put a lesion under the lens to see what each model predicts and which part of the image it relied on.</p></div>{SCOPE}</div>""")

summary_path = rd / "summary.json"
summary = load_summary(str(summary_path), summary_path.stat().st_mtime) if summary_path.exists() else None

tab_dx, tab_res, tab_rob, tab_about = st.tabs(["Analyse an image", "Compare the models", "Robustness", "How it works"])


def empty_state():
    html(f"""<div class="note-box"><p style="margin:0 0 8px"><b>There are no trained models in</b> <code>{escape(str(rd))}</code>.</p>
<p style="margin:0">Run <code>notebooks/Lab_Project_Colab.ipynb</code> in Google Colab with a GPU, unzip
<code>lab_project_results.zip</code> into the <code>Lab_Project</code> folder, then reload this page.</p></div>""")


# ------------------------------------------------------------------ tab 1: analyse
with tab_dx:
    if not models:
        empty_state()
    else:
        left, right = st.columns([1, 2.4], gap="large")
        with left:
            st.markdown("#### Choose an image")
            up = st.file_uploader("Upload a dermoscopy image (JPG or PNG)", type=["jpg", "jpeg", "png"])
            sample = None
            test_csv = rd / "splits" / "test.csv"
            if test_csv.exists():
                tdf = pd.read_csv(test_csv)
                tdf = tdf[tdf.image_path.map(lambda p: Path(p).exists())]
                if len(tdf):
                    cls = st.selectbox("Or pick a held-out test image of class", ["(none)"] + [c for c in CLASSES if c in set(tdf.class_name)],
                                       format_func=lambda c: "Choose a class" if c == "(none)" else f"{CLASS_NAMES[c]} ({c})")
                    if cls != "(none)":
                        sub = tdf[tdf.class_name == cls].reset_index(drop=True)
                        k = st.number_input(f"Image number (1 to {len(sub)})", 1, len(sub), 1)
                        sample = sub.iloc[int(k) - 1]
            img, truth = None, None
            if up is not None:
                img = Image.open(up).convert("RGB")
            elif sample is not None:
                img, truth = Image.open(sample.image_path).convert("RGB"), sample.class_name
            chosen = st.multiselect("Models to compare", list(models), default=list(models)[:2], format_func=lambda n: LABEL.get(n, n))
            if img is not None:
                st.image(img, caption=f"Original image, {img.width} × {img.height} px" + (f". Known diagnosis: {CLASS_NAMES[truth]}" if truth else ""),
                         width="stretch")

        with right:
            if img is None:
                html(f"""<div class="waiting"><svg viewBox="0 0 160 160" width="150" height="150" aria-hidden="true">{tick_ring()}</svg>
<p>Upload an image or pick a test image, and each model's reading appears here.</p></div>""")
            elif not chosen:
                html("<p class='fine'>Select at least one model.</p>")
            else:
                outs = {}
                for n in chosen:
                    m, cfg, ck = get_model(str(models[n]), models[n].stat().st_mtime)
                    t0 = time.perf_counter()
                    e = explain(m, cfg, img)
                    e["ms"] = (time.perf_counter() - t0) * 1000
                    e["overlay"] = overlay(e["view"], e["cam"], alpha=cam_alpha)
                    outs[n] = e
                cols = st.columns(len(outs), gap="large")
                for col, (n, e) in zip(cols, outs.items()):
                    c = CLASSES[e["pred_idx"]]
                    p = float(e["probs"][e["pred_idx"]])
                    pm = float(sum(e["probs"][i] for i, k in enumerate(CLASSES) if k in MALIGNANT))
                    grp = (f'<span class="group m">malignant group, {pm:.0%}</span>' if c in MALIGNANT
                           else f'<span class="group b">benign group, {1 - pm:.0%}</span>')
                    verdict = ""
                    if truth:
                        verdict = ('<span class="verdict ok">Matches the known diagnosis.</span>' if c == truth
                                   else f'<span class="verdict no">Known diagnosis is {CLASS_NAMES[truth]}.</span>')
                    order = np.argsort(e["probs"])[::-1]
                    bars = "".join(
                        f'<div class="{"top" if i == e["pred_idx"] else ""}" style="display:contents">'
                        f'<span title="{CLASS_NAMES[CLASSES[i]]}">{CLASSES[i]}</span>'
                        f'<span class="t"><i style="--p:{e["probs"][i]:.4f};--k:{rank}"></i></span>'
                        f'<span class="n">{e["probs"][i]:.1%}</span></div>'
                        for rank, i in enumerate(order))
                    with col:
                        html(f"""<div class="reading" style="--c:{COLOR.get(n, INK)}">
<div class="who"><i style="background:{COLOR.get(n, INK)}"></i>{LABEL.get(n, n)}</div>
{lens(e["view"], e["overlay"], f"{LABEL.get(n, n)} heatmap for {CLASS_NAMES[c]}")}
<div class="dx">{CLASS_NAMES[c]}<small>{c}</small></div>
<div class="conf">{p:.1%} confidence {grp}</div>
<div>{verdict}</div>
<div class="bars" style="--c:{COLOR.get(n, INK)}">{bars}</div>
<p class="fine" style="margin-top:12px">Prediction and heatmap took {e["ms"]:.0f} ms on this computer's CPU.</p></div>""")
                if len(outs) >= 2:
                    preds = {LABEL.get(n, n): CLASS_NAMES[CLASSES[e["pred_idx"]]] for n, e in outs.items()}
                    if len(set(preds.values())) == 1:
                        st.markdown(f"Both models read this lesion as **{next(iter(preds.values()))}**.")
                    else:
                        st.markdown("The models disagree: " + "; ".join(f"{k} says **{v}**" for k, v in preds.items()) + ".")
                st.caption("The heatmap (Grad-CAM) shows which regions raised the predicted class's score; red counts most. "
                           "Hover over or focus a lens to see the image without it.")


# ------------------------------------------------------------------ tab 2: compare
def run(n):
    return summary["runs"].get(n) if summary else None


def dumbbells(b, i, rows):
    out = []
    for key, lab, ref in rows:
        vb, vi = b(key), i(key)
        lo, hi = min(vb, vi), max(vb, vi)
        d = vi - vb
        cls = "up" if d > 0.0005 else ("down" if d < -0.0005 else "")
        ref_html = f'<span class="ref" style="--r:{ref:.4f}" title="Liu et al. reported {ref:.3f}"></span>' if ref is not None else ""
        out.append(f'<span class="lab">{lab}</span>'
                   f'<span class="tr" style="--b:{vb:.4f};--i:{vi:.4f}">{ref_html}'
                   f'<span class="seg" style="left:{lo * 100:.2f}%;width:{(hi - lo) * 100:.2f}%;--o:{"left" if d >= 0 else "right"}"></span>'
                   f'<span class="dot b" title="Original {vb:.3f}"></span><span class="dot i" title="Improved {vi:.3f}"></span></span>'
                   f'<span class="val">{vb:.3f} to <b>{vi:.3f}</b> <span class="{cls}">({d * 100:+.1f})</span></span>')
    return f'<div class="db">{"".join(out)}</div>'


with tab_res:
    if not summary:
        empty_state()
    else:
        b, i = run("baseline"), run("improved")
        names = [n for n in ORDER if n in summary["runs"]]
        if b and i:
            bt, it = b["test"], i["test"]
            zb, zi = bt["classes_with_zero_recall"], it["classes_with_zero_recall"]
            missing = (f"The original model never recognised {', '.join(zb)}" if zb else "The original model recognised every class")
            missing += (f"; the improved model still misses {', '.join(zi)}." if zi else "; the improved model recognises all eight.")
            html(f"""<p class="lede">On the same {i['n_test']:,} test images, macro-F1 went from {bt['macro_f1']:.3f} to {it['macro_f1']:.3f}
and accuracy from {bt['accuracy']:.3f} to {it['accuracy']:.3f}. {missing}</p>""")
            html(f"""<div class="legend"><span style="--c:{GRAPHITE}">Original model</span><span style="--c:{HEMA}">Improved model</span>
<span class="ref" style="--c:{EOSIN}">Reported by Liu et al. (2025)</span><span class="plain">Scale 0 to 1; change in percentage points</span></div>""")
            rows = [("accuracy", "Accuracy", PAPER_RESULTS["accuracy"]), ("precision", "Macro precision", PAPER_RESULTS["precision"]),
                    ("recall", "Macro recall", PAPER_RESULTS["recall"]), ("macro_f1", "Macro F1", PAPER_RESULTS["macro_f1"]),
                    ("balanced_accuracy", "Balanced accuracy", None), ("auc_macro_ovr", "Macro AUC", None),
                    ("sens", "Malignant sensitivity", None), ("spec", "Malignant specificity", None)]

            def getter(t):
                return lambda k: t["binary"]["sensitivity"] if k == "sens" else (t["binary"]["specificity"] if k == "spec" else t[k])
            html(dumbbells(getter(bt), getter(it), rows))
            sig = summary.get("significance_vs_baseline", {}).get("improved")
            if sig:
                st.caption(f"McNemar test on paired predictions: {sig['b_only_correct']} images are right only with the improved model, "
                           f"{sig['a_only_correct']} only with the original (p = {sig['p_value']:.2g}).")

        st.markdown("### Every class, side by side")
        metric = st.radio("Per-class measure", ["recall", "precision", "f1", "auc"], horizontal=True,
                          format_func={"recall": "Recall (sensitivity)", "precision": "Precision", "f1": "F1", "auc": "AUC"}.get)
        fig = go.Figure()
        for n in names:
            pc = run(n)["test"]["per_class"]
            fig.add_bar(name=LABEL.get(n, n), x=[f"{c}<br><span style='font-size:11px'>n={pc[c]['support']}</span>" for c in CLASSES],
                        y=[pc[c][metric] for c in CLASSES], marker_color=COLOR.get(n), marker_line_width=0)
        plot_style(fig, 400, barmode="group", bargap=0.28, yaxis=dict(range=[0, 1.02]))
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
        st.caption("AK, DF, VASC and SCC are the rare classes the improvement targets.")

        st.markdown("### Where the errors go")
        cols = st.columns(len(names))
        scale = [[0, "#FFFFFF"], [0.35, "#D9CCEB"], [1, HEMA]]
        for col, n in zip(cols, names):
            cm = np.array(run(n)["test"]["confusion_matrix"], float)
            cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
            fig = go.Figure(go.Heatmap(z=cmn, x=CLASSES, y=CLASSES, colorscale=scale, zmin=0, zmax=1, showscale=False, xgap=2, ygap=2,
                                       text=[[f"{v:.2f}" if v >= 0.05 else "" for v in rv] for rv in cmn], texttemplate="%{text}", textfont=dict(size=10),
                                       customdata=cm.astype(int), hovertemplate="true %{y}, predicted %{x}: %{customdata} images<extra></extra>"))
            plot_style(fig, 400, yaxis=dict(autorange="reversed", title="true class"), xaxis=dict(title="predicted class", side="bottom"))
            fig.update_layout(margin=dict(t=36, l=4, r=4, b=4), title=dict(text=LABEL.get(n, n), font=dict(family=FONT_DISPLAY, size=17), x=0))
            col.plotly_chart(fig, width="stretch", config=PLOT_CFG)
        st.caption("Each row is one true class and sums to 1. A strong diagonal means the model gets that class right.")

        st.markdown("### Training, epoch by epoch")
        fig = go.Figure()
        for n in names:
            hp = rd / n / "history.csv"
            if hp.exists():
                h = load_history(str(hp), hp.stat().st_mtime)
                fig.add_scatter(x=h.epoch, y=h.val_macro_f1, name=f"{LABEL.get(n, n)}, validation macro-F1", line=dict(color=COLOR.get(n), width=3))
                fig.add_scatter(x=h.epoch, y=h.train_acc, name=f"{LABEL.get(n, n)}, training accuracy", line=dict(color=COLOR.get(n), width=1.5, dash="dot"))
        plot_style(fig, 380, xaxis_title="epoch", yaxis=dict(range=[0, 1]))
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

        st.markdown("### What each model costs")
        rows = []
        for n in names:
            c = run(n)["compute"]
            rows.append({"Model": LABEL.get(n, n), "Parameters (M)": c["params_m"], "GFLOPs per image": c["gflops_per_image"],
                         "Training (min)": round(c["train_time_total_s"] / 60, 1), "Seconds per epoch": c["train_time_per_epoch_s"],
                         "ms per image, batched": c["test_ms_per_image_batched"], "ms per image, CPU": c["latency_ms_batch1_cpu"],
                         "Trained on": c["gpu"] or c["device"]})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        comp = pd.read_csv(rd / "comparison.csv", index_col=0) if (rd / "comparison.csv").exists() else None
        if comp is not None:
            with st.expander("Full comparison table"):
                st.dataframe(comp, width="stretch", height=min(36 * (len(comp) + 1), 900))
                st.download_button("Download the table as CSV", comp.to_csv().encode(), "comparison.csv", "text/csv")
        g = rd / "figures" / "gradcam_gallery.png"
        if g.exists():
            with st.expander("Heatmaps for one test image of each class"):
                st.image(str(g), width="stretch")


# ------------------------------------------------------------------ tab 3: robustness
with tab_rob:
    rob = summary.get("robustness") if summary else None
    if not rob:
        html("<p class='fine'>Robustness results appear here after the notebook has run (<code>results/robustness.json</code>).</p>")
    else:
        html("""<p class="lede">The same test images, changed the way real dermatoscopes change them: turned, darker or brighter,
noisy, out of focus or heavily compressed. A robust model keeps its score.</p>""")
        names = [n for n in ORDER if n in rob]
        perts = list(rob[names[0]].keys())
        fig = go.Figure()
        for p in perts:
            vals = [rob[n][p]["macro_f1"] for n in names]
            fig.add_shape(type="line", x0=min(vals), x1=max(vals), y0=p, y1=p, line=dict(color=RULE, width=4), layer="below")
        for n in names:
            fig.add_scatter(name=LABEL.get(n, n), y=perts, x=[rob[n][p]["macro_f1"] for p in perts], mode="markers",
                            marker=dict(color=COLOR.get(n), size=13, line=dict(width=2, color=SLIDE)),
                            hovertemplate="%{y}: macro-F1 %{x:.3f}<extra>" + LABEL.get(n, n) + "</extra>")
        plot_style(fig, 110 + 44 * len(perts), yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, 1], title="test macro-F1"))
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
        tbl = pd.DataFrame({f"{LABEL.get(n, n)}": [rob[n][p]["macro_f1_drop"] for p in perts] for n in names}, index=perts)
        st.markdown("**Loss of macro-F1 compared with the unchanged images** (smaller is better)")
        st.dataframe(tbl.style.format("{:+.3f}").background_gradient(cmap="RdPu", vmin=0, vmax=max(0.05, float(tbl.max().max()))),
                     width="stretch")


# ------------------------------------------------------------------ tab 4: how it works
with tab_about:
    a, b2 = st.columns([1.5, 1], gap="large")
    with a:
        st.markdown("""
### The model we started from
In Assignment 2 we rebuilt the network of Liu et al. (2025). It is a ResNet-50-style network in which every 3×3 convolution
is replaced by a pyramid split attention module: four depthwise branches with 3, 5, 7 and 9 pixel kernels, each weighted by
ECA channel attention. The last stage uses inverted-residual blocks. We trained it from scratch for 10 epochs on up to
3,000 images per class.

### What held it back
| | Problem | What we saw in Assignment 2 |
|---|---|---|
| L1 | Rare classes ignored | Dermatofibroma and squamous cell carcinoma were never predicted correctly (recall 0.00); actinic keratosis only 0.12 |
| L2 | Weak features from scratch | Training accuracy reached only 0.49 after 10 epochs: the model under-fits |
| L3 | Fragile to image changes | Training images were only cropped and flipped horizontally |
| L4 | No explanation | The model gives a label and nothing else |

### What we changed
The network, data, split, image size and 10-epoch budget stay the same.

- **Rare classes** (L1): class-balanced focal loss, and the best epoch is picked by validation macro-F1 instead of accuracy.
- **Better starting point** (L2): ImageNet ResNet-50 weights are copied into every layer with the same shape; the attention modules start fresh.
- **Realistic variation** (L3): rotation up to 180°, vertical and horizontal flips, scale crops and colour jitter.
- **Explanations** (L4): a Grad-CAM heatmap for every prediction.
- AdamW, a cosine learning-rate schedule with one warm-up epoch, dropout 0.3 and gradient clipping.

A third run trains the improved recipe without the ImageNet weights, to show how much each part contributes.
""")
    with b2:
        st.markdown("""
### Who did what
**Muhammad Abdur Rehman** implemented the improved model and training code (loss, transfer learning, augmentation,
training pipeline), built this interface and co-wrote the report.

**Hassan Zameer** ran the evaluation and metrics, the robustness study and the Grad-CAM analysis, prepared figures and
results, and co-wrote the report.

**Hamza Azeem** analysed the reproduced model and gathered evidence for its limitations, reviewed the literature on
improvement techniques, prepared figures and results, and co-wrote the report.

### Code
- Lab project: [skin-lesion-psa-eca-improved](https://github.com/itzabdurrehman01/skin-lesion-psa-eca-improved)
- Assignment 2 baseline: [skin-lesion-psa-eca-reproduction](https://github.com/itzabdurrehman01/skin-lesion-psa-eca-reproduction)

### Sources
Liu H. et al., *Scientific Reports* 15, 6116 (2025).
Lin T.-Y. et al., focal loss, ICCV 2017.
Cui Y. et al., class-balanced loss, CVPR 2019.
Selvaraju R. R. et al., Grad-CAM, ICCV 2017.
Wang Q. et al., ECA-Net, CVPR 2020.
ISIC 2019 Challenge data: Tschandl 2018, Codella 2018, Combalia 2019.

CS-444 Deep Learning, Fall 2026, Air University Islamabad.
""")
