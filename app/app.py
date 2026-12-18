"""SkinLesion Lab: a deep learning course project on skin lesion classification.

    streamlit run app/app.py

Pages: an overview, the DermaMNIST deep learning lab (model zoo, experiments, inside the network, train a model) and the
ISIC 2019 PSA-ECA project (reads ./results from the Colab notebook).
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui import REPO_URL, inject_css  # noqa: E402

st.set_page_config(page_title="SkinLesion Lab", page_icon="◎", layout="wide")
inject_css()

nav = st.navigation({
    "Deep learning lab": [
        st.Page("views/overview.py", title="Overview", default=True),
        st.Page("views/lab_zoo.py", title="Model zoo", url_path="zoo"),
        st.Page("views/lab_experiments.py", title="Experiments", url_path="experiments"),
        st.Page("views/lab_inside.py", title="Inside the network", url_path="inside"),
        st.Page("views/lab_train.py", title="Train a model", url_path="train"),
    ],
    "Lab project": [st.Page("views/isic.py", title="PSA-ECA on ISIC 2019", url_path="isic")],
}, position="top")

nav.run()

with st.sidebar:
    st.divider()
    st.markdown(f"[Source code on GitHub]({REPO_URL})")
    st.caption("A research and teaching prototype. It is not a medical device and must not be used for diagnosis. "
               "Show any skin lesion that worries you to a dermatologist.")
