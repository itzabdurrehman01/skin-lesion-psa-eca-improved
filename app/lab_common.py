"""Shared loading code for the deep learning lab pages (DermaMNIST runs in ./results_lab)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from skinlesion.lab import gate as G  # noqa: E402
from skinlesion.lab.data import CLASS_NAMES, CLASSES, DEFAULT_PATH, URL, load, load_display  # noqa: E402
from skinlesion.lab.models import ARCH_LABEL  # noqa: E402
from skinlesion.lab.train import load_run  # noqa: E402
from ui import BENIGN, EOSIN, GRAPHITE, HEMA, OCHRE, callout, html  # noqa: E402

LAB_DIR = Path(os.environ.get("SKIN_LAB_RESULTS") or ROOT / "results_lab")
ZOO_ORDER = ["softmax", "mlp", "cnn", "resnet20", "psa_eca_baseline", "psa_eca_improved"]
ZOO_COLOR = {"softmax": "#C3BCD2", "mlp": GRAPHITE, "cnn": BENIGN, "resnet20": OCHRE,
             "psa_eca_baseline": EOSIN, "psa_eca_improved": HEMA}
VARIANT_COLORS = [HEMA, EOSIN, BENIGN, OCHRE, GRAPHITE]
MALIGNANT = {"AK", "BCC", "MEL"}


@st.cache_resource(show_spinner=False)
def _gate(path: str, key: float):
    return G.Gate(Path(path))


def passes_gate(im, key: str) -> bool:
    """Stops posters, documents and ordinary photos before a network names a lesion in them. Shows the reason and a way to overrule it."""
    if not G.available(LAB_DIR) or _gate(str(LAB_DIR), (LAB_DIR / "gate" / "model.pt").stat().st_mtime).is_lesion(im):
        return True
    callout("<b>This does not look like a photo of a skin lesion, so no diagnosis is given.</b> The networks only know skin lesions and "
            "would name one in any picture, even a poster, often with very high confidence. Use a sharp close-up in which the lesion "
            "fills most of the picture.", "stop")
    return st.checkbox("It is a close-up of a skin lesion. Read it anyway", key=key)


def mtime_key(d: Path) -> float:
    return max((p.stat().st_mtime for p in d.glob("*/metrics.json")), default=0.0)


@st.cache_data(show_spinner=False)
def _load_runs(path: str, key: float) -> dict:
    runs = {}
    for m in sorted(Path(path).glob("*/metrics.json")):
        r = json.load(open(m))
        h = m.parent / "history.csv"
        r["history"] = pd.read_csv(h) if h.exists() else None
        runs[m.parent.name] = r
    return runs


def all_runs() -> dict:
    return _load_runs(str(LAB_DIR), mtime_key(LAB_DIR))


def zoo_runs() -> dict:
    runs = all_runs()
    return {n: runs[n] for n in ZOO_ORDER if n in runs}


def experiment_runs() -> dict:
    """{group: [run, ...]} in the order the training script defines them."""
    out: dict = {}
    for n, r in all_runs().items():
        g = r["spec"].get("group")
        if g and g not in ("zoo", "playground", "main"):
            out.setdefault(g, []).append(r)
    try:
        sys.path.insert(0, str(ROOT / "scripts"))
        from train_lab import EXPERIMENTS
        order = {s.name: i for i, s in enumerate(EXPERIMENTS)}
        groups = list(dict.fromkeys(s.group for s in EXPERIMENTS))
        out = {g: sorted(out[g], key=lambda r: order.get(r["name"], 99)) for g in groups if g in out}
    except Exception:
        pass
    return out


@st.cache_resource(show_spinner="Loading the images")
def dataset(size: int = 32):
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    return load(DEFAULT_PATH, size=size)


@st.cache_resource(show_spinner=False)
def display_images(split: str = "test"):
    return load_display(DEFAULT_PATH, split)


@st.cache_resource(show_spinner="Loading the model")
def model_of(name: str, key: float):
    return load_run(LAB_DIR / name)


def get_model(name: str):
    return model_of(name, (LAB_DIR / name / "model.pt").stat().st_mtime)


def label_of(r: dict) -> str:
    return r.get("label") or r["spec"].get("title") or ARCH_LABEL.get(r["spec"]["arch"], r["name"])


def data_ready() -> bool:
    return DEFAULT_PATH.exists()


def missing_data_note():
    html(f"""<div class="note-box"><p style="margin:0 0 8px"><b>The DermaMNIST images are not in</b> <code>{DEFAULT_PATH}</code>.</p>
<p style="margin:0">Download <code>dermamnist_64.npz</code> (about 100 MB) from <a href="{URL}">Zenodo</a> into the
<code>data</code> folder, then reload this page.</p></div>""")


def missing_runs_note():
    html(f"""<div class="note-box"><p style="margin:0 0 8px"><b>No trained lab models in</b> <code>{LAB_DIR}</code> yet.</p>
<p style="margin:0">Run <code>python scripts/train_lab.py</code> from the <code>Lab_Project</code> folder (about 50 minutes on a
laptop CPU), or train a model yourself on the <i>Train a model</i> page.</p></div>""")


def fmt_pct(v: float) -> str:
    return f"{v:.1%}"


def class_axis() -> list[str]:
    return list(CLASSES)


__all__ = ["CLASSES", "CLASS_NAMES", "LAB_DIR", "ZOO_ORDER", "ZOO_COLOR", "VARIANT_COLORS", "MALIGNANT", "all_runs", "zoo_runs",
           "experiment_runs", "dataset", "display_images", "get_model", "label_of", "data_ready", "missing_data_note",
           "missing_runs_note", "np"]
