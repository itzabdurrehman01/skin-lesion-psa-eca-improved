"""Inside the network: predictions, Grad-CAM, saliency, feature maps, filters, embeddings, adversarial examples, layer table."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from lab_common import (CLASS_NAMES, CLASSES, MALIGNANT, ZOO_COLOR, data_ready, dataset, display_images, get_model, label_of,
                        missing_data_note, missing_runs_note, passes_gate, zoo_runs)
from skinlesion.lab import introspect as I
from nav import view_of
from skinlesion.lab.diagnose import BadImage, frame, open_image
from ui import FONT_BODY, HEMA, INK, PLOT_CFG, RULE, callout, html, plot_style

html("""<div class="mast slim"><div><h1>Inside the network</h1>
<p>Pick a trained model and one test image, then look at what happens between the pixels and the answer:
where the model looks, what each layer detects, how it arranges the classes, and how easily it can be fooled.</p></div></div>""")

if not data_ready():
    missing_data_note()
    st.stop()
runs = zoo_runs()
if not runs:
    missing_runs_note()
    st.stop()

data = dataset()
imgs64, labels = display_images("test")
names = list(runs)


def big(a: np.ndarray, px: int = 224, smooth=True) -> Image.Image:
    return Image.fromarray(a).resize((px, px), Image.BICUBIC if smooth else Image.NEAREST)


def heat(m: np.ndarray, cmap="magma") -> np.ndarray:
    return (matplotlib.colormaps[cmap](m)[..., :3] * 255).astype(np.uint8)


def mosaic(maps: np.ndarray, cols: int = 8, cell: int = 64, cmap="magma", gap: int = 3) -> Image.Image:
    """maps: (N,h,w) any range, or (N,h,w,3) in [0,1]."""
    n = len(maps)
    rows = -(-n // cols)
    out = np.full((rows * (cell + gap) - gap, cols * (cell + gap) - gap, 3), 243, np.uint8)
    for k, m in enumerate(maps):
        if m.ndim == 2:
            m = (m - m.min()) / max(m.max() - m.min(), 1e-8)
            tile = heat(m, cmap)
        else:
            tile = (m * 255).astype(np.uint8)
        tile = np.asarray(Image.fromarray(tile).resize((cell, cell), Image.NEAREST))
        r, c = divmod(k, cols)
        out[r * (cell + gap): r * (cell + gap) + cell, c * (cell + gap): c * (cell + gap) + cell] = tile
    return Image.fromarray(out)


def to_input(a64: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(a64).permute(2, 0, 1)[None].float()
    s = data.train.x.shape[-1]
    if s != x.shape[-1]:
        x = F.interpolate(x, size=(s, s), mode="area").round()
    return x.clamp(0, 255).to(torch.uint8)


# ------------------------------------------------------------------ choose
c1, c2, c3 = st.columns([1.2, 1, 1])
with c1:
    best = max(names, key=lambda n: runs[n]["test"]["macro_f1"])
    pick = st.selectbox("Model", names, index=names.index(best), format_func=lambda n: label_of(runs[n]))
with c2:
    cls = st.selectbox("Test image of class", CLASSES, index=CLASSES.index("MEL"), format_func=lambda c: f"{CLASS_NAMES[c]} ({c})")
with c3:
    pool = np.flatnonzero(labels == CLASSES.index(cls))
    k = st.number_input(f"Image number (1 to {len(pool)})", 1, len(pool), 1)
up = st.file_uploader("Or upload your own image (it is shrunk to the model's input size)", type=["jpg", "jpeg", "png", "webp", "bmp"])
if up is not None:
    try:
        whole = open_image(up.getvalue())
        im = frame(whole)
    except BadImage as e:
        callout(str(e), "stop")
        st.stop()
    if not passes_gate(whole, f"gate_inside_{up.file_id}"):
        st.image(whole, width=260)
        st.stop()
    a64, truth = np.array(im.resize((64, 64), Image.BICUBIC)), None
else:
    idx = int(pool[int(k) - 1])
    a64, truth = imgs64[idx], CLASSES[int(labels[idx])]

model, spec, ck = get_model(pick)
x8 = to_input(a64)
x = data.normalize(x8)
with torch.no_grad():
    probs = F.softmax(model.eval()(x), 1)[0].numpy()
pred = int(probs.argmax())
color = ZOO_COLOR.get(pick, HEMA)

view = view_of("inside")

# ------------------------------------------------------------------ prediction + heatmaps
if view == "heatmaps":
    a, b = st.columns([1, 1.3], gap="large")
    with a:
        order = np.argsort(probs)[::-1]
        bars = "".join(f'<div class="{"top" if i == pred else ""}" style="display:contents">'
                       f'<span title="{CLASS_NAMES[CLASSES[i]]}">{CLASSES[i]}</span>'
                       f'<span class="t"><i style="--p:{probs[i]:.4f};--k:{r}"></i></span><span class="n">{probs[i]:.1%}</span></div>'
                       for r, i in enumerate(order))
        verdict = ""
        if truth:
            verdict = ('<span class="verdict ok">Matches the known diagnosis.</span>' if CLASSES[pred] == truth
                       else f'<span class="verdict no">Known diagnosis is {CLASS_NAMES[truth]}.</span>')
        grp = '<span class="group m">malignant group</span>' if CLASSES[pred] in MALIGNANT else '<span class="group b">benign group</span>'
        html(f"""<div class="reading" style="--c:{color}"><div class="who"><i style="background:{color}"></i>{label_of(runs[pick])}</div>
<div class="dx">{CLASS_NAMES[CLASSES[pred]]}<small>{CLASSES[pred]}</small></div>
<div class="conf">{probs[pred]:.1%} confidence {grp}</div><div>{verdict}</div>
<div class="bars" style="--c:{color}">{bars}</div></div>""")
    with b:
        if getattr(model, "conv", False):
            cam, _, _ = I.gradcam(model, x, pred)
            sal = I.saliency(model, x, pred)
            base = np.asarray(big(a64, 224)).astype(float)
            cam_big = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC)) / 255
            ov = (0.5 * base + 0.5 * heat(cam_big, "jet")).astype(np.uint8)
            sal_big = np.asarray(Image.fromarray((sal * 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC)) / 255
            i1, i2, i3 = st.columns(3)
            i1.image(big(a64), caption="The image (64 px, enlarged)", width="stretch")
            i2.image(Image.fromarray(ov), caption="Grad-CAM: regions that raised the score", width="stretch")
            i3.image(Image.fromarray(heat(sal_big, "magma")), caption="SmoothGrad saliency: pixels the score is most sensitive to", width="stretch")
            st.caption(f"The model sees the image at {spec.size}×{spec.size} pixels. Grad-CAM (Selvaraju et al. 2017) weights the last "
                       "feature maps by the gradient of the predicted class. The saliency map is the gradient of that score with "
                       "respect to each input pixel (Simonyan et al. 2014), averaged over 24 noisy copies (SmoothGrad, Smilkov et al. 2017).")
        else:
            st.image(big(a64), caption="The image (64 px, enlarged)", width=224)
            st.info("This model has no convolutional feature maps, so Grad-CAM does not apply. Its weights are shown on the "
                    "Feature maps and filters view.")

# ------------------------------------------------------------------ feature maps + filters
if view == "features":
    if getattr(model, "conv", False):
        layers = I.conv_layers(model)
        lay = st.select_slider("Layer (from input to output)", layers, value=layers[min(1, len(layers) - 1)])
        fm = I.feature_maps(model, x, lay)
        strongest = np.argsort(fm.reshape(len(fm), -1).mean(1))[::-1][:32]
        st.image(mosaic(fm[strongest], cols=8, cell=72), caption=f"The {min(32, len(fm))} most active of {len(fm)} channels in {lay}, "
                 f"each {fm.shape[1]}×{fm.shape[2]}. Bright means strongly activated.", width="stretch")
        st.caption("Early layers respond to colours and edges; deeper layers respond to larger patterns and are coarser "
                   "because pooling or strided convolutions have shrunk the map.")
        w = I.first_conv_filters(model)
        if w is not None:
            st.markdown("**First-layer filters**")
            st.image(mosaic(w[:64], cols=16, cell=40), caption=f"{len(w)} learned {w.shape[1]}×{w.shape[2]} colour kernels, each "
                     "rescaled to full contrast.", width="stretch")
    else:
        tmpl = I.linear_templates(model, spec.size)
        if tmpl is not None:
            st.image(mosaic(tmpl, cols=7, cell=120), caption="One weight template per class: " +
                     ", ".join(CLASSES) + ". Softmax regression scores an image by how well it matches each template.",
                     width="stretch")
        else:
            w = model.body[1].weight.detach().view(-1, 3, spec.size, spec.size).permute(0, 2, 3, 1).numpy()[:32]
            lo, hi = w.min((1, 2, 3), keepdims=True), w.max((1, 2, 3), keepdims=True)
            st.image(mosaic((w - lo) / (hi - lo + 1e-8), cols=8, cell=72), caption="Weights of 32 of the 512 first-layer units, as "
                     "images. Each unit looks at the whole picture at once, so it cannot reuse a detector across positions.",
                     width="stretch")

# ------------------------------------------------------------------ embedding space
if view == "embedding":
    @st.cache_data(show_spinner="Embedding the test set")
    def emb(name: str, key: float):
        m, _, _ = get_model(name)
        z = I.embeddings(m, data.normalize(data.test.x))
        xy, var = I.pca2(z)
        with torch.no_grad():
            pred = m(data.normalize(data.test.x)).argmax(1).numpy()
        return xy, var, z.mean(0), np.linalg.svd(z - z.mean(0), full_matrices=False)[2][:2], pred

    xy, var, mu, comps, tpred = emb(pick, runs[pick]["train_time_s"])
    with torch.no_grad():
        here = ((model.embed(x).numpy() - mu) @ comps.T)[0]
    y = data.test.y.numpy()
    palette = ["#C2517D", "#553C9A", "#B98222", "#2F7A6E", "#24183A", "#B9B2C9", "#E07B39"]
    fig = go.Figure()
    for ci, c in enumerate(CLASSES):
        m = y == ci
        fig.add_scattergl(x=xy[m, 0], y=xy[m, 1], mode="markers", name=f"{c} ({m.sum()})",
                          marker=dict(size=5 if c != "NV" else 4, color=palette[ci], opacity=0.75 if c != "NV" else 0.35),
                          hovertemplate=f"{CLASS_NAMES[c]}<extra></extra>")
    fig.add_scatter(x=[here[0]], y=[here[1]], mode="markers", name="this image",
                    marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=INK, width=3)))
    plot_style(fig, 520, xaxis=dict(title=f"first principal component ({var[0]:.0%} of variance)", zeroline=False),
               yaxis=dict(title=f"second component ({var[1]:.0%})", zeroline=False))
    fig.update_layout(legend=dict(orientation="v", y=1, x=1.02))
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
    st.caption("Every test image as the vector the model builds just before its final layer, projected to two dimensions "
               "with PCA. Well-separated colour clouds mean the network has learned features that tell the classes apart; the "
               "softmax regression's 'embedding' is the raw pixels, for comparison.")

# ------------------------------------------------------------------ adversarial
if view == "attack":
    eps = st.slider("Attack strength ε (out of 255 per pixel)", 0, 16, 2)
    x01 = x8.float() / 255
    adv, delta, padv = I.fgsm(model, x01, pred, eps / 255, data.mean, data.std)  # push away from the current answer
    a1, a2, a3, _ = st.columns([1, 1, 1, 0.6])
    a1.image(big(a64), caption=f"Original: {CLASSES[pred]} at {probs[pred]:.0%}", width="stretch")
    d = delta[0].permute(1, 2, 0).numpy()
    dv = ((d / max(np.abs(d).max(), 1e-8)) * 0.5 + 0.5)
    a2.image(big((dv * 255).astype(np.uint8), smooth=False), caption="The added noise, amplified to be visible", width="stretch")
    adv_img = (adv[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    pa = int(padv.argmax())
    a3.image(big(adv_img, smooth=False), caption=f"Attacked: {CLASSES[pa]} at {padv[pa]:.0%}", width="stretch")
    if eps and pa != pred:
        html(f"<p class='verdict no'>A change of at most {eps}/255 per pixel flipped the answer from "
             f"{CLASS_NAMES[CLASSES[pred]]} to {CLASS_NAMES[CLASSES[pa]]}.</p>")
    elif eps:
        html(f"<p class='verdict ok'>The prediction survived ε = {eps}/255. Try a larger step or another image.</p>")
    st.caption("The fast gradient sign method (Goodfellow et al. 2015) moves every pixel by ε in the direction that most "
               "increases the loss for the model's current answer. The attacked image is shown at the model's input resolution.")

# ------------------------------------------------------------------ architecture
if view == "layers":
    tbl = pd.DataFrame(I.layer_table(model, spec.size))
    total = int(sum(p.numel() for p in model.parameters()))
    html(f"<p>{label_of(runs[pick])}: <b>{total:,}</b> trainable parameters in {len(tbl)} layers, "
         f"{(runs[pick].get('flops') or 0) / 1e6:.1f} million floating-point operations per {spec.size}×{spec.size} image.</p>")
    st.dataframe(tbl, hide_index=True, width="stretch", height=min(38 * (len(tbl) + 1), 640),
                 column_config={"params": st.column_config.NumberColumn("parameters", format="localized"),
                                "output": "output shape (channels x height x width)"})
