"""Overview: what is in the app and where each deep learning idea from the course appears."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from lab_common import data_ready, experiment_runs, label_of, zoo_runs
from ui import SCOPE, html

html(f"""<div class="mast"><div><h1>SkinLesion Lab</h1>
<p>A deep learning course project on skin lesion images. We reproduced the PSA-ECA attention network of Liu et al. (2025),
found where it fails, improved it, and built a lab around it: <b>six architectures and seven one-factor experiments</b> trained
here on DermaMNIST, tools to look inside each network, and a page to train your own.</p></div>{SCOPE}</div>""")

zoo = zoo_runs() if data_ready() else {}
groups = experiment_runs() if data_ready() else {}
if zoo:
    best = max(zoo, key=lambda n: zoo[n]["test"]["macro_f1"])
    t = zoo[best]["test"]
    unique = {round(r["train_time_s"], 3): r for r in list(zoo.values()) + [r for v in groups.values() for r in v]}
    n_runs = len(unique)  # the reference CNN appears in several experiments but is trained once
    total_min = sum(unique) / 60
    html(f"""<div class="facts">
<div><b>{len(zoo)}</b><span>architectures in the model zoo</span></div>
<div><b>{len(groups)}</b><span>one-factor experiments</span></div>
<div><b>{t['macro_f1']:.3f}</b><span>best test macro-F1, {label_of(zoo[best])}</span></div>
<div><b>{t['accuracy']:.1%}</b><span>its test accuracy on 2,005 images</span></div>
<div><b>{total_min:.0f} min</b><span>of CPU training, {n_runs} separate runs</span></div></div>""")

st.markdown("### Where to find each idea from the course")
rows = [
    ("Linear models, softmax and cross-entropy", "Model zoo: softmax regression; Inside the network: class templates"),
    ("Multilayer perceptrons", "Model zoo: MLP; Inside the network: first-layer weights"),
    ("Convolution, pooling, receptive fields", "Model zoo: Simple CNN; Inside the network: filters and feature maps"),
    ("Residual connections", "Model zoo: ResNet-20"),
    ("Attention (pyramid split attention, ECA)", "Model zoo: PSA-ECA; PSA-ECA on ISIC 2019"),
    ("Optimisers: SGD, momentum, Adam, AdamW", "Experiments: Optimiser"),
    ("Learning rate and schedules", "Experiments: Learning rate, LR schedule"),
    ("Batch normalisation and batch size", "Experiments: Batch normalisation, Batch size"),
    ("Overfitting and regularisation (dropout, augmentation, weight decay)", "Experiments: Regularisation; Model zoo: learning curves"),
    ("Class imbalance: weighted loss, focal loss, resampling", "Experiments: Class imbalance; Model zoo: our improvement"),
    ("Evaluation: precision, recall, F1, AUC, confusion matrix, bootstrap CIs", "Model zoo: leaderboard and one model in depth"),
    ("Calibration and temperature scaling", "Model zoo: reliability diagram"),
    ("Explainability: Grad-CAM and saliency maps", "Inside the network: prediction and heatmaps"),
    ("Representation learning", "Inside the network: embedding space (PCA)"),
    ("Adversarial examples (FGSM)", "Model zoo: robustness curve; Inside the network: adversarial attack"),
    ("Transfer learning", "PSA-ECA on ISIC 2019: ImageNet weights copied into the improved model"),
    ("Hyper-parameter tuning in practice", "Train a model"),
]
st.dataframe(pd.DataFrame(rows, columns=["Concept", "Where it is in the app"]), hide_index=True, width="stretch",
             height=38 * (len(rows) + 1))

a, b = st.columns(2, gap="large")
with a:
    st.markdown("""
### The two datasets
**DermaMNIST** (MedMNIST v3, Yang et al. 2023) holds 10,015 dermatoscope images from HAM10000 in seven classes, with an
official 7,007 / 1,003 / 2,005 split. The lab trains on it at 32×32 pixels so every model fits a laptop CPU.

**ISIC 2019** holds 25,331 full-resolution images in eight classes. The full-size PSA-ECA models are trained on it in
Google Colab with a GPU (see the notebook in `notebooks/`), and their results appear on the PSA-ECA on ISIC 2019 page.
""")
with b:
    st.markdown("""
### How to retrain everything
```
python scripts/train_lab.py            # the model zoo and all experiments, about 50 minutes on a CPU
python scripts/train_lab.py --part zoo # only the six architectures
```
Each run writes its weights, epoch log, test predictions and metrics to `results_lab/<run>/`.
""")
st.caption("A teaching and research prototype. It is not a medical device and must not be used for diagnosis.")
