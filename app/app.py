"""SkinLesion Lab: a deep learning course project on skin lesion classification.

    streamlit run app/app.py

Pages (see nav.py): overview, analyse an image, the DermaMNIST deep learning lab (model zoo, experiments, inside the network,
train a model) and the ISIC 2019 PSA-ECA project (reads ./results from the Colab notebook).
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nav  # noqa: E402
from ui import inject_css  # noqa: E402

st.set_page_config(page_title="SkinLesion Lab", page_icon="◎", layout="wide", initial_sidebar_state="auto")   # open on wide windows, folded on narrow ones
inject_css()

page = nav.build()
nav.sidebar(page)
here = nav.current(page)
if "skinlesion.lab.diagnose" not in sys.modules:        # only the first visit after a start waits for these
    with st.spinner("Starting the app. This happens once and can take up to half a minute."):
        import pandas, plotly.graph_objects, torch, torchvision  # noqa: E401, F401
        import skinlesion.gradcam, skinlesion.lab.diagnose  # noqa: E401, F401
with st.container(key=f"page_{here}_{nav.view_of(here)}"):   # a new key per view, so the entrance plays once for each
    nav.subnav(here)
    page.run()
