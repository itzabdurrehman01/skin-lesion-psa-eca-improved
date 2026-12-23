"""The app's map: every page and every view inside it. The sidebar lists all of them; ?view=... opens one directly."""
from __future__ import annotations

import streamlit as st

from ui import REPO_URL, html, tick_ring

# (group, [(key, file, title, icon, {view slug: label})])
MAP = [
    ("Start", [
        ("home", "views/overview.py", "Overview", ":material/home:", {}),
        ("analyse", "views/analyse.py", "Analyse an image", ":material/center_focus_strong:", {}),
    ]),
    ("Deep learning lab", [
        ("zoo", "views/lab_zoo.py", "Model zoo", ":material/leaderboard:",
         {"board": "Leaderboard", "curves": "Learning curves", "classes": "Results by class", "recipe": "Our improvement",
          "depth": "One model in depth", "noise": "Adversarial noise"}),
        ("experiments", "views/lab_experiments.py", "Experiments", ":material/science:",
         {"optimiser": "Optimiser", "rate": "Learning rate", "schedule": "LR schedule", "imbalance": "Class imbalance",
          "regularisation": "Regularisation", "batchnorm": "Batch normalisation", "batchsize": "Batch size"}),
        ("inside", "views/lab_inside.py", "Inside the network", ":material/visibility:",
         {"heatmaps": "Prediction and heatmaps", "features": "Feature maps and filters", "embedding": "Embedding space",
          "attack": "Adversarial attack", "layers": "Architecture"}),
        ("train", "views/lab_train.py", "Train a model", ":material/model_training:", {}),
    ]),
    ("Lab project", [
        ("isic", "views/isic.py", "PSA-ECA on ISIC 2019", ":material/biotech:",
         {"image": "Analyse an image", "compare": "Compare the models", "robustness": "Robustness", "method": "Method and team"}),
    ]),
]
INFO = {key: (title, views) for _, items in MAP for key, _, title, _, views in items}
PAGES: dict = {}

LOGO = (f'<svg viewBox="0 0 160 160" aria-hidden="true"><circle cx="80" cy="80" r="78" fill="#F6F5FA"/>'
        f'<g class="sweep">{tick_ring()}</g><circle cx="80" cy="80" r="56" fill="#E9D3DE"/><circle cx="74" cy="84" r="27" fill="#8B5E86"/>'
        f'<circle cx="86" cy="76" r="13" fill="#553C9A"/></svg>')


def build():
    """Create the st.Page objects once per run and return the page to show."""
    PAGES.clear()
    groups = {g: [] for g, _ in MAP}
    for g, items in MAP:
        for key, file, title, icon, _ in items:
            PAGES[key] = st.Page(file, title=title, icon=icon, default=key == "home", **({} if key == "home" else {"url_path": key}))
            groups[g].append(PAGES[key])
    return st.navigation(groups, position="hidden")


def current(page) -> str:
    return next(k for k, p in PAGES.items() if p.url_path == page.url_path)


def view_of(key: str) -> str:
    """The view named in the address, or the page's first one."""
    views = INFO[key][1]
    v = st.query_params.get("view")
    return v if v in views else next(iter(views), "")


def sidebar(page):
    here = current(page)
    on = view_of(here)
    with st.sidebar:
        html(f'<div class="brand">{LOGO}<div><b>SkinLesion Lab</b><span>CS-444 Deep Learning</span></div></div>')
        for g, items in MAP:
            html(f'<div class="navhead">{g}</div>')
            for key, _, title, icon, views in items:
                with st.container(key=f"{'pgon' if key == here else 'pg'}_{key}"):
                    st.page_link(PAGES[key], label=title, icon=icon, width="stretch")
                for slug, label in views.items():
                    with st.container(key=f"{'subon' if key == here and slug == on else 'sub'}_{key}_{slug}"):
                        st.page_link(PAGES[key], label=label, query_params={"view": slug}, width="stretch")
        html(f'<div class="navfoot">A research and teaching prototype, not a medical device. Show any skin lesion that worries you '
             f'to a dermatologist.<br><a href="{REPO_URL}" target="_blank">Source code on GitHub</a></div>')


def subnav(key: str):
    """The page's views as a row of links, shown only on narrow screens where the sidebar is folded away."""
    views = INFO[key][1]
    if views:
        with st.container(key="subnav", horizontal=True, gap="small"):
            for slug, label in views.items():
                with st.container(key="here" if slug == view_of(key) else f"other_{slug}", width="content"):
                    st.page_link(PAGES[key], label=label, query_params={"view": slug})
