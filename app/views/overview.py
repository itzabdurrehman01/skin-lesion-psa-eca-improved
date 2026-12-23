"""Overview: what is in the app and where each deep learning idea from the course appears."""
from __future__ import annotations

import json

import streamlit as st

from lab_common import LAB_DIR, data_ready, experiment_runs, label_of, zoo_runs
from nav import PAGES
from ui import SCOPE, fact, facts, html

html(f"""<div class="mast"><div><h1>SkinLesion Lab</h1>
<p>Can a small neural network tell a harmless mole from a skin cancer? This course project rebuilds a published attention network,
improves it, and tests every training choice along the way. Put your own photo under the lens, or look at the evidence.</p></div>{SCOPE}</div>""")
with st.container(horizontal=True, gap="small"):
    if st.button("Analyse an image", type="primary", icon=":material/center_focus_strong:"):
        st.switch_page(PAGES["analyse"])
    if st.button("Train a model", icon=":material/model_training:"):
        st.switch_page(PAGES["train"])
st.write("")

zoo = zoo_runs() if data_ready() else {}
groups = experiment_runs() if data_ready() else {}
if zoo:
    best = max(zoo, key=lambda n: zoo[n]["test"]["macro_f1"])
    t = zoo[best]["test"]
    unique = {round(r["train_time_s"], 3): r for r in list(zoo.values()) + [r for v in groups.values() for r in v]}
    n_runs = len(unique)  # the reference CNN appears in several experiments but is trained once
    total_min = sum(unique) / 60
    main = LAB_DIR / "analyser" / "analyser.json"
    items = []
    if main.exists():
        m = json.load(open(main))
        items = [fact(m["test"]["accuracy"] * 100, "test accuracy of the image analyser", 1, "%"),
                 fact(m["test"]["macro_f1"], "its macro-F1 over seven classes", 3),
                 fact(m["alert_test"]["sensitivity"] * 100, "of malignant test images raise its alert", 0, "%")]
    else:
        items = [fact(t["accuracy"] * 100, f"best lab test accuracy, {label_of(zoo[best])}", 1, "%"), fact(t["macro_f1"], "its macro-F1", 3)]
    facts(*items, fact(n_runs, f"models trained for the lab, {total_min:.0f} CPU minutes"), fact(len(groups), "one-factor experiments"))

st.markdown("### Where to find each idea from the course")
rows = [
    ("Linear models, softmax, cross-entropy", [("Leaderboard", "zoo", "board"), ("Class templates", "inside", "features")]),
    ("Multilayer perceptrons", [("Leaderboard", "zoo", "board"), ("First-layer weights", "inside", "features")]),
    ("Convolution, pooling, receptive fields", [("Feature maps and filters", "inside", "features")]),
    ("Residual connections and attention", [("Leaderboard", "zoo", "board"), ("PSA-ECA on ISIC 2019", "isic", "method")]),
    ("Optimisers and learning rate", [("Optimiser", "experiments", "optimiser"), ("Learning rate", "experiments", "rate"), ("LR schedule", "experiments", "schedule")]),
    ("Batch normalisation and batch size", [("Batch normalisation", "experiments", "batchnorm"), ("Batch size", "experiments", "batchsize")]),
    ("Over-fitting and regularisation", [("Regularisation", "experiments", "regularisation"), ("Learning curves", "zoo", "curves")]),
    ("Class imbalance", [("Class imbalance", "experiments", "imbalance"), ("Our improvement", "zoo", "recipe")]),
    ("Evaluation: F1, AUC, confusion matrix", [("Results by class", "zoo", "classes"), ("One model in depth", "zoo", "depth")]),
    ("Calibration and temperature scaling", [("Reliability diagram", "zoo", "depth")]),
    ("Ensembles and test-time augmentation", [("Analyse an image", "analyse", "")]),
    ("Explainability: Grad-CAM and saliency", [("Prediction and heatmaps", "inside", "heatmaps")]),
    ("Representation learning", [("Embedding space", "inside", "embedding")]),
    ("Adversarial examples", [("Adversarial noise", "zoo", "noise"), ("Adversarial attack", "inside", "attack")]),
    ("Transfer learning", [("Method and team", "isic", "method")]),
    ("Tuning hyper-parameters", [("Train a model", "train", "")]),
]
html('<table class="index">' + "".join(
    f"<tr><td>{idea}</td><td>" + "".join(f'<a href="{page}{f"?view={v}" if v else ""}" target="_self">{lab}</a>' for lab, page, v in links) + "</td></tr>"
    for idea, links in rows) + "</table>")

a, b = st.columns(2, gap="large")
with a:
    st.markdown("""
### The two datasets
**DermaMNIST** (MedMNIST v3, Yang et al. 2023) holds 10,015 dermatoscope images from HAM10000 in seven classes, with an
official 7,007 / 1,003 / 2,005 split. The lab experiments use it at 32×32 pixels so every model fits a laptop CPU; the image
analyser's two networks use the full 64×64.

**ISIC 2019** holds 25,331 full-resolution images in eight classes. The full-size PSA-ECA models are trained on it in
Google Colab with a GPU (see the notebook in `notebooks/`). Original and improved models are compared on the
[PSA-ECA on ISIC 2019](isic?view=compare) page.
""")
with b:
    st.markdown("""
### How to retrain everything
```
python scripts/train_lab.py            # everything, about 2.5 hours on a laptop CPU
python scripts/build_analyser.py       # then this, for the Analyse page
```
Each run writes its weights, epoch log, test predictions and metrics to `results_lab/<run>/`.
""")
st.caption("A teaching and research prototype. It is not a medical device and must not be used for diagnosis.")
