"""Analyse an image: upload one or more photos (or take a test image) and read the diagnosis, the evidence and the doubts."""
from __future__ import annotations

import base64
import io
from html import escape

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from lab_common import CLASS_NAMES, CLASSES, LAB_DIR, data_ready, display_images
from skinlesion.lab import diagnose as D
from ui import BENIGN, EOSIN, callout, data_uri, header, html, tick_ring

ABOUT = {
    "AK": "A rough, scaly patch caused by sun damage. It is not cancer yet but can turn into one.",
    "BCC": "The most common skin cancer. It grows slowly and rarely spreads, but needs treatment.",
    "BKL": "A harmless growth such as a seborrhoeic keratosis or an age spot.",
    "DF": "A small, firm, harmless bump, often on the legs.",
    "MEL": "The most dangerous common skin cancer. Early treatment matters a great deal.",
    "NV": "An ordinary mole. Harmless, although a changing mole should be checked.",
    "VASC": "A harmless lesion made of blood vessels, such as an angioma.",
}

header("Analyse an image", "Upload a close-up photo of a skin lesion, ideally taken through a dermatoscope. Two neural networks read it from "
       "eight orientations and show their answer, how sure they are, and what they looked at.")

if not D.available(LAB_DIR):
    callout("The analysis models are not ready. Run <code>python scripts/train_lab.py --part main</code> and then "
            "<code>python scripts/build_analyser.py</code> in the project folder, and reload this page.")
    st.stop()


@st.cache_resource(show_spinner="Loading the two networks")
def analyser(key: float):
    return D.Analyser(LAB_DIR)


KEY = max(p.stat().st_mtime for d in ("analyser", "gate") for p in (LAB_DIR / d).glob("*.json"))
tool = analyser(KEY)


@st.cache_data(show_spinner=False, max_entries=64)
def read(raw: bytes, key: float) -> D.Result:
    torch.set_num_threads(8)
    return tool.analyse(D.open_image(raw))


def heat(m: np.ndarray, cmap: str) -> np.ndarray:
    return matplotlib.colormaps[cmap](m)[..., :3] * 255


def blend(view: Image.Image, m: np.ndarray, cmap: str, strength: float) -> tuple[Image.Image, Image.Image]:
    base = view.resize((360, 360), Image.BICUBIC)
    mb = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((360, 360), Image.BICUBIC)) / 255
    a = strength * (0.35 + 0.65 * mb[..., None])
    return base, Image.fromarray(((1 - a) * np.asarray(base, float) + a * heat(mb, cmap)).clip(0, 255).astype(np.uint8))


@st.cache_data(show_spinner=False)
def samples() -> dict:
    """A few test images of every class, as PNG bytes: {class: [bytes, ...]}."""
    imgs, labels = display_images("test")
    out = {}
    for i, c in enumerate(CLASSES):
        out[c] = []
        for j in np.flatnonzero(labels == i)[:12]:
            b = io.BytesIO()
            Image.fromarray(imgs[j]).save(b, "PNG")
            out[c].append(b.getvalue())
    return out


# ------------------------------------------------------------------ choose
ss = st.session_state
ss.setdefault("upload_round", 0)


def use_sample(c):
    n = ss.get("sample_n", {})
    n[c] = n.get(c, -1) + 1
    ss.sample_n, ss.sample = n, c
    ss.upload_round += 1            # empties the uploader, so the sample is what gets shown


ups = st.file_uploader("Photos of skin lesions (JPG, PNG, WebP or BMP). You can add several at once.",
                       type=["jpg", "jpeg", "png", "webp", "bmp"], accept_multiple_files=True, key=f"up{ss.upload_round}")
if data_ready():
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        st.markdown("Or try a test image:")
        for c in CLASSES:
            st.button(CLASS_NAMES[c], key=f"s_{c}", on_click=use_sample, args=(c,), help="Click again for another one", type="tertiary")

items = [(u.name, u.getvalue(), None) for u in ups or []]
if items:
    ss.pop("sample", None)
elif ss.get("sample") and data_ready():
    pool = samples()[ss.sample]
    k = ss.sample_n[ss.sample] % len(pool)
    items = [(f"Test image {k + 1}, {CLASS_NAMES[ss.sample].lower()}", pool[k], ss.sample)]

if not items:
    t = tool.meta["test"]
    html(f"""<div class="exam"><div class="lens"><svg viewBox="0 0 160 160" aria-hidden="true"><circle cx="80" cy="80" r="66" fill="#EFEBF7"/>{tick_ring()}</svg></div>
<div><div class="dx">Nothing under the lens yet</div><p class="about">Add a photo above, or pick a test image to see how it works.
Your photos stay on this computer.</p><p class="about" style="margin-top:14px">On 2,005 test images it had never seen, this analyser
named the right one of seven classes {t['accuracy']:.0%} of the time, and raised the alert for {tool.meta['alert_test']['sensitivity']:.0%} of the
malignant lesions. It also raised it for {1 - tool.meta['alert_test']['specificity']:.0%} of the harmless ones. Never use it in place of a doctor.</p></div></div>""")
    st.stop()

results, failed = [], []
with st.spinner(f"Reading {len(items)} image{'s' if len(items) > 1 else ''}"):
    for name, raw, truth in items:
        try:
            results.append((name, truth, read(raw, KEY)))
        except D.BadImage as e:
            failed.append((name, str(e)))
for name, why in failed:
    callout(f"<b>{escape(name)}</b>: {escape(why)}", "stop")
if not results:
    st.stop()


def status(r: D.Result) -> str:
    return "Not a familiar image" if r.unfamiliar else ("Alert" if r.alert else "No alert")


pick = 0
if len(results) > 1:
    tbl = pd.DataFrame([{"Image": r.view.resize((64, 64)), "File": n, "Reading": "" if r.unfamiliar else CLASS_NAMES[r.code],
                         "Confidence": None if r.unfamiliar else r.confidence, "Malignant group": None if r.unfamiliar else r.malignant,
                         "Status": status(r)} for n, _, r in results])
    tbl["Image"] = [data_uri(im) for im in tbl["Image"]]
    pc = st.column_config.ProgressColumn
    st.dataframe(tbl, hide_index=True, width="stretch", row_height=52, column_config={
        "Image": st.column_config.ImageColumn(width="small"), "Confidence": pc(format="percent", min_value=0, max_value=1),
        "Malignant group": pc(format="percent", min_value=0, max_value=1)})
    pick = st.selectbox("Show in detail", range(len(results)), format_func=lambda i: results[i][0])
name, truth, r = results[pick]

# ------------------------------------------------------------------ the reading
c1, c2 = st.columns([1, 1], gap="large")
layer = c1.segmented_control("Show on the lens", ["Regions", "Pixels", "Photo only"], default="Regions", required=True,
                             help="Regions is Grad-CAM; Pixels is SmoothGrad saliency.")
strength = c2.slider("Heatmap strength", 0.1, 0.9, 0.55, 0.05, disabled=layer == "Photo only")
base, over = blend(r.view, r.saliency if layer == "Pixels" else r.cam, "magma" if layer == "Pixels" else "jet",
                   0.0 if layer == "Photo only" else strength)
hint = "" if layer == "Photo only" else "Hover over the lens to see the photo alone"
lens = (f'<div><div class="lens" tabindex="0" role="img" aria-label="{escape(name)} with heatmap"><img src="{data_uri(base)}" alt="">'
        f'<img class="cam" src="{data_uri(over)}" alt=""><div class="scan"></div><svg viewBox="0 0 160 160">{tick_ring()}</svg></div>'
        f'<p class="fine hint">{hint}</p></div>')
level, color = tool.meta["alert_level"], EOSIN if r.code in D.MALIGNANT else BENIGN

if r.unfamiliar:
    html(f"""<div class="exam">{lens}<div><div class="dx">This does not look like a photo of a skin lesion</div>
<p class="about">No diagnosis is given. The networks only know skin lesions and would name one in any picture, even a poster, often with very
high confidence. Use a sharp close-up in which the lesion fills most of the picture.</p></div></div>""")
    st.caption(f"Two checks look at every photo. Skin lesion check: {r.skin:.0%} sure it is a lesion"
               + (f" (needs {tool.gate.meta['threshold']:.0%})" if tool.gate else "")
               + f". Difference from the training images: {r.distance:.0f} (limit {tool.meta['distance_limit']:.0f}). "
               f"Together they wrongly turn away about {tool.meta['test_unfamiliar_rate']:.1%} of real test images.")
    if not st.checkbox("It is a close-up of a skin lesion. Read it anyway", key=f"anyway_{name}"):
        st.stop()

order = np.argsort(r.probs)[::-1]
bars = "".join(f'<div class="{"top" if i == r.pred else ""}" style="display:contents"><span>{CLASS_NAMES[CLASSES[i]]}</span>'
               f'<span class="t"><i style="--p:{r.probs[i]:.4f};--k:{k}"></i></span><span class="n">{r.probs[i]:.1%}</span></div>'
               for k, i in enumerate(order))
verdict = ""
if truth:
    verdict = ('<p class="verdict ok" style="margin:8px 0 0">Matches the known diagnosis.</p>' if truth == r.code
               else f'<p class="verdict no" style="margin:8px 0 0">The known diagnosis is {CLASS_NAMES[truth].lower()}.</p>')
risk = (f"<b>Alert.</b> The malignant classes together reach {r.malignant:.0%}, above the alert level of {level:.0%}. A real lesion like this should be seen by a doctor."
        if r.alert else f"No alert. The malignant classes together reach {r.malignant:.0%}, below the alert level of {level:.0%}. This does not rule out cancer.")
html(f"""<div class="exam" style="--c:{color}">{lens if not r.unfamiliar else '<div></div>'}<div>
<div class="head"><div><div class="dx">{CLASS_NAMES[r.code]}</div><p class="about">{ABOUT[r.code]}</p>{verdict}</div>
<div class="dial" style="--p:{r.confidence:.4f}" role="img" aria-label="{r.confidence:.0%} confident"><svg viewBox="0 0 112 112"><circle cx="56" cy="56" r="46" fill="none" stroke="#ECE9F4" stroke-width="9"/>
<circle class="v" cx="56" cy="56" r="46" fill="none" stroke="{color}" stroke-width="9"/></svg><div>{r.confidence:.0%}<small>confident</small></div></div></div>
<div class="risk" style="--p:{r.malignant:.4f};--lv:{level * 100:.1f}%"><div class="row"><span>Malignant classes together</span><b>{r.malignant:.0%}</b></div>
<div class="bar"><i></i></div><p>{risk}</p></div>
<div class="bars">{bars}</div></div></div>""")

doubts = []
if r.confidence < 0.5:
    doubts.append(f"no class reaches 50%; the runner-up is {CLASS_NAMES[CLASSES[order[1]]].lower()} at {r.probs[order[1]]:.0%}")
if r.agreement < 0.75:
    doubts.append(f"only {r.agreement * 8:.0f} of 8 orientations of the photo give this answer")
tops = {n: int(p.argmax()) for n, p in r.member_probs.items()}
if len(set(tops.values())) > 1:
    doubts.append("the two networks disagree")
st.write("")
if doubts:
    callout("<b>Uncertain reading:</b> " + "; ".join(doubts) + ".")

# ------------------------------------------------------------------ evidence
st.markdown("### Most similar training images")
imgs, labels = display_images("train")
same = sum(c == r.code for _, c, _ in r.neighbours)
html('<div class="near">' + "".join(
    f'<figure><img src="{data_uri(Image.fromarray(imgs[i]).resize((160, 160), Image.BICUBIC))}" alt="{CLASS_NAMES[c]}">'
    f'<figcaption>{CLASS_NAMES[c]}<br><span>{s:.0%} similar</span></figcaption></figure>' for i, c, s in r.neighbours) + "</div>")
st.caption(f"{same} of the {len(r.neighbours)} closest images have the predicted diagnosis. Similarity compares what the networks saw, not raw colours.")

with st.expander("What each network said"):
    lab = {"main_ce": "Network A, tuned for accuracy", "main_focal": "Network B, tuned for rare classes"}
    st.dataframe(pd.DataFrame({lab[n]: p for n, p in r.member_probs.items()} | {"Together": r.probs},
                              index=[CLASS_NAMES[c] for c in CLASSES]).style.format("{:.1%}").background_gradient(cmap="Purples", vmin=0, vmax=1),
                 width="stretch")
    st.caption(f"The final answer weighs A by {tool.meta['weights'][0]:.0%} and B by {tool.meta['weights'][1]:.0%}, a mix chosen on the validation images.")


def report() -> bytes:
    def uri(im):
        b = io.BytesIO()
        im.save(b, "PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    rows = "".join(f"<tr><td>{CLASS_NAMES[CLASSES[i]]}</td><td>{r.probs[i]:.1%}</td></tr>" for i in order)
    warn = "<p><b>The image is unlike the training images, so this reading is only a guess.</b></p>" if r.unfamiliar else ""
    return f"""<!doctype html><meta charset="utf-8"><title>SkinLesion Lab reading</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:720px;margin:40px auto;color:#24183A}}img{{width:300px;border-radius:8px;margin-right:12px}}
td{{padding:4px 24px 4px 0;border-bottom:1px solid #ddd}}</style><h1>{CLASS_NAMES[r.code]}, {r.confidence:.0%}</h1><p>{escape(name)}</p>{warn}
<img src="{uri(base)}" alt="Photo"><img src="{uri(over)}" alt="Heatmap"><p>{risk}</p><table>{rows}</table>
<p>Made by SkinLesion Lab, a student research prototype. It is not a medical device and must not be used for diagnosis.</p>""".encode()


st.download_button("Download this reading", report(), "skinlesion_reading.html", "text/html", icon=":material/download:")
