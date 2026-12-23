"""Shared design system for SkinLesion Lab: H&E-stain colours, type, CSS and small HTML builders."""
from __future__ import annotations

import base64
import io
import math
from html import escape

import streamlit as st
from PIL import Image

INK = "#24183A"          # hematoxylin, darkest
HEMA = "#553C9A"         # improved model
EOSIN = "#C2517D"        # highlights, paper reference, malignant
GRAPHITE = "#8C8798"     # original model
OCHRE = "#B98222"        # ablation
BENIGN = "#2F7A6E"
SLIDE = "#F6F5FA"        # background (slide glass)
RULE = "#E0DCEA"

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
        --slide:#F6F5FA; --rule:#E0DCEA; --muted:#635B78; --night:#1D1430; --ease:cubic-bezier(.2,.7,.2,1); }
@property --n { syntax: "<integer>"; inherits: false; initial-value: 0; }
@property --a { syntax: "<number>"; inherits: false; initial-value: 0; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button, .stApp td, .stApp th,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-baseweb="select"] div { font-family: 'Schibsted Grotesk', 'Segoe UI', system-ui, sans-serif; }
.stApp { color: var(--ink); }
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3, [data-testid="stMain"] h4 { font-family: 'Young Serif', Georgia, serif; font-weight: 400; color: var(--ink); letter-spacing: 0; }
.stApp { background: var(--slide); }
[data-testid="stMainBlockContainer"] { padding: 3.2rem 3rem 4rem; max-width: 1320px; }
[data-testid="stMain"] h3 { font-size: 1.4rem; padding: 1.1rem 0 .4rem; }
[data-testid="stDecoration"], [data-testid="stAppDeployButton"] { display: none; }
header[data-testid="stHeader"] { background: transparent; }

/* sidebar: every page and every view, always listed */
[data-testid="stSidebar"] { background: var(--night); border-right: 0; min-width: 272px; }
[data-testid="stSidebar"] * { --tc: #CBC2DE; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span { color: var(--tc); }
[data-testid="stSidebarHeader"] { height: 2.6rem; padding-bottom: 0; margin-bottom: 0; }
[data-testid="stSidebarUserContent"] { padding: 0 .8rem 1.4rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0; }
[data-testid="stSidebar"] [data-testid="stElementContainer"] { margin: 0; }
.brand { display: flex; gap: 12px; align-items: center; padding: 0 8px 14px; }
.brand svg { width: 42px; height: 42px; flex: none; }
.brand .sweep { transform-origin: 80px 80px; animation: turn 14s linear infinite; }
@keyframes turn { to { transform: rotate(360deg); } }
.brand b { display: block; font-family: 'Young Serif', Georgia, serif; font-weight: 400; font-size: 1.22rem; line-height: 1.15; color: #fff; }
.brand span { font-size: .8rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.navhead { font-size: .8rem; color: #A093BD; padding: 12px 10px 4px; }
[data-testid="stSidebar"] [class*="st-key-sub"] [data-testid="stIconMaterial"], .st-key-subnav [data-testid="stIconMaterial"] { display: none; }
[class*="st-key-sub"] [data-testid="stPageLink-NavLink"] > :has([data-testid="stIconMaterial"]) { display: none; }
.st-key-subnav [data-testid="stPageLink-NavLink"] { background: #fff; border: 1px solid var(--rule); padding: 3px 11px; }
.st-key-subnav p { font-weight: 400; }
.st-key-subnav .st-key-here [data-testid="stPageLink-NavLink"] { background: var(--hema); border-color: var(--hema); } .st-key-subnav .st-key-here p { color: #fff; }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] { position: relative; width: 100%; padding: 4px 10px; border-radius: 7px; min-height: 31px; margin: 0; transition: background .18s var(--ease); }
[data-testid="stSidebar"] [data-testid="stPageLink"], [data-testid="stSidebar"] [data-testid="stPageLink"] > div { width: 100%; }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p { font-size: .95rem; line-height: 1.3; transition: color .18s, transform .22s var(--ease); }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover { background: rgba(255,255,255,.08); }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover p { color: #fff; transform: translateX(3px); }
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:focus-visible { outline: 2px solid #E58BB0; outline-offset: -2px; }
[data-testid="stSidebar"] [class*="st-key-pg_"] [data-testid="stPageLink-NavLink"] { background: transparent; }
[data-testid="stSidebar"] [class*="st-key-pgon_"] [data-testid="stPageLink-NavLink"] { background: rgba(255,255,255,.1); }
[data-testid="stSidebar"] [class*="st-key-pgon_"] p, [data-testid="stSidebar"] [class*="st-key-pgon_"] span { color: #fff; font-weight: 600; }
[data-testid="stSidebar"] [class*="st-key-sub"] [data-testid="stPageLink-NavLink"] { margin-left: 21px; width: calc(100% - 21px); padding: 2px 10px 2px 14px; min-height: 24px; border-radius: 0 7px 7px 0; border-left: 1px solid rgba(255,255,255,.16); background: transparent; }
[data-testid="stSidebar"] [class*="st-key-sub_"] p { font-size: .87rem; font-weight: 400; color: #BDB2D4; }
[data-testid="stSidebar"] [class*="st-key-subon_"] p { font-size: .87rem; }
[data-testid="stSidebar"] [class*="st-key-sub"] [data-testid="stPageLink-NavLink"]:hover { background: rgba(255,255,255,.07); }
[data-testid="stSidebar"] [class*="st-key-subon_"] p { color: #fff; font-weight: 600; }
[data-testid="stSidebar"] [class*="st-key-subon_"] [data-testid="stPageLink-NavLink"]::before { content: ""; position: absolute; left: -2px; top: 3px; bottom: 3px; width: 3px; border-radius: 2px; background: #E58BB0; animation: mark .35s var(--ease) both; }
@keyframes mark { from { transform: scaleY(0); } }
.navfoot { margin: 18px 10px 0; padding-top: 14px; border-top: 1px solid rgba(255,255,255,.14); font-size: .8rem; line-height: 1.5; color: #A99FC0; }
.navfoot a { color: #F0B9D0 !important; }
.st-key-subnav { display: none; }

/* one entrance per page, then charts draw from the axis outwards */
[class*="st-key-page_"] { animation: enter .45s var(--ease) both; }
@keyframes enter { from { opacity: 0; transform: translateY(10px); } }
[data-testid="stPlotlyChart"] { background: #fff; border: 1px solid var(--rule); border-radius: 10px; overflow: hidden; }
.js-plotly-plot .cartesianlayer { animation: wipe 1s var(--ease) .15s both; }
.st-key-live .js-plotly-plot .cartesianlayer { animation: none; }
@keyframes wipe { from { clip-path: inset(0 100% 0 0); } to { clip-path: inset(0 0 0 0); } }
[data-testid="stMain"] button { transition: background .18s, border-color .18s, transform .12s var(--ease); }
[data-testid="stMain"] button:active { transform: scale(.98); }
[data-testid="stFileUploaderDropzone"] { background: #fff; border: 1.5px dashed #B7A9D6; border-radius: 10px; transition: border-color .2s, background .2s; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--hema); background: #FBFAFE; }


/* masthead */
.mast { display: grid; grid-template-columns: 1fr auto; gap: 32px; align-items: center; padding: 8px 0 22px; border-bottom: 1px solid var(--rule); margin-bottom: 6px; }
.mast h1 { font-size: 2.7rem; line-height: 1.05; margin: 0 0 10px; padding: 0; }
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
.stTabs [data-baseweb="tab-list"] { gap: 24px; border-bottom: 1px solid var(--rule); }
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
[data-testid="stSkillsNudgeAnchor"] { display: none; }
.dx small {white-space:nowrap;display:inline-block; font-family: 'Schibsted Grotesk', sans-serif; font-size: .95rem; color: var(--muted); margin-left: 6px; }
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
.stApp p.lede, .lede { font-family: 'Young Serif', Georgia, serif; font-size: 1.4rem; font-weight: 400; line-height: 1.38; max-width: 40em; margin: 6px 0 18px; }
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

/* slim page header and fact row */
.mast.slim { grid-template-columns: 1fr; padding-bottom: 16px; margin-bottom: 18px; }
.mast.slim h1 { font-size: 2.2rem; margin-bottom: 8px; }
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); margin: 4px 0 26px; background: #fff; border: 1px solid var(--rule); border-radius: 10px; }
.facts > div { padding: 16px 20px 15px; }
.facts > div + div { border-left: 1px solid var(--rule); }
.facts b { display: block; font-family: 'Schibsted Grotesk', sans-serif; font-weight: 600; font-size: 1.75rem; line-height: 1.15; color: var(--hema); }
.facts .cnt::before { content: attr(data-pre) counter(n) attr(data-post); counter-reset: n var(--n); --n: var(--to); animation: count 1.1s var(--ease) both; }
@keyframes count { from { --n: 0; } }
.facts span { font-size: .87rem; color: var(--muted); }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }

.index { width: 100%; border-collapse: collapse; background: #fff; border: 1px solid var(--rule); border-radius: 10px; border-spacing: 0; margin-bottom: 14px; }
.index td { border: 0; border-top: 1px solid var(--rule); padding: 10px 18px; vertical-align: top; } .index tr:first-child td { border-top: 0; }
.index td:first-child { width: 42%; }
.index a { color: var(--hema) !important; margin-right: 18px; text-decoration: underline; text-decoration-color: #CDBFEA; text-underline-offset: 3px; transition: text-decoration-color .2s; }
.index a:hover { text-decoration-color: var(--hema); }

/* analyse page */
.exam { display: grid; grid-template-columns: minmax(230px, 340px) 1fr; gap: 40px; align-items: start; background: #fff; border: 1px solid var(--rule); border-radius: 14px; padding: 28px 32px; }
.exam .lens { width: 100%; margin: 0; }
.exam .lens .scan { position: absolute; inset: 9%; border-radius: 50%; overflow: hidden; pointer-events: none; }
.exam .lens .scan::before { content: ""; position: absolute; left: 0; right: 0; height: 34%; top: -34%; background: linear-gradient(to bottom, rgba(255,255,255,0), rgba(255,255,255,.75)); border-bottom: 2px solid #fff; animation: scan 1.1s cubic-bezier(.45,0,.55,1) .1s 1 both; }
@keyframes scan { from { top: -34%; } to { top: 101%; } }
.exam .lens .cam { animation-delay: .75s; }
.exam .hint { text-align: center; margin-top: 10px; }
.exam .head { display: flex; gap: 22px; align-items: center; justify-content: space-between; }
.exam .dx { font-size: 2.1rem; }
.exam .about { color: var(--muted); max-width: 52ch; margin: 0; line-height: 1.5; }
.dial { flex: none; width: 112px; height: 112px; position: relative; }
.dial svg { width: 100%; height: 100%; transform: rotate(-90deg); }
.dial .v { stroke-dasharray: calc(var(--a) * 289) 289; --a: var(--p); animation: sweepdial 1.2s var(--ease) .7s both; }
@keyframes sweepdial { from { --a: 0; } }
.dial div { position: absolute; inset: 0; display: grid; place-content: center; text-align: center; font-weight: 700; font-size: 1.45rem; line-height: 1; }
.dial div small { font-weight: 400; font-size: .74rem; color: var(--muted); margin-top: 4px; }
.risk { margin: 20px 0 4px; }
.risk .row { display: flex; justify-content: space-between; font-size: .92rem; margin-bottom: 7px; }
.risk .bar { position: relative; height: 10px; border-radius: 5px; background: linear-gradient(90deg, #DCEDEA 0 var(--lv), #F6DDE7 var(--lv) 100%); }
.risk .bar i { position: absolute; top: -4px; width: 4px; height: 18px; margin-left: -2px; border-radius: 2px; background: var(--ink); left: calc(var(--p) * 100%); animation: slidein 1s var(--ease) .8s both; }
@keyframes slidein { from { left: 0; } }
.risk p { margin: 8px 0 0; font-size: .9rem; }
.callout { border-radius: 10px; padding: 12px 16px; margin: 0 0 14px; line-height: 1.5; max-width: 90ch; }
.callout.warn { background: #FBEFD9; color: #5E3F08; } .callout.stop { background: #F9E3EB; color: #7A2145; }
.exam .bars { grid-template-columns: 158px 1fr 54px; }
.near { display: grid; grid-template-columns: repeat(auto-fill, minmax(112px, 1fr)); gap: 14px; }
.near figure { margin: 0; } .near img { width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 8px; display: block; transition: transform .25s var(--ease); }
.near figure:hover img { transform: scale(1.04); }
.near figcaption { font-size: .85rem; line-height: 1.35; margin-top: 6px; } .near figcaption span { color: var(--muted); }

@media (max-width: 760px) {
  .mast { grid-template-columns: 1fr; } .scope { display: none; } .mast h1 { font-size: 2.3rem; }
  .facts { grid-template-columns: 1fr 1fr; } .facts > div + div { border-left: 0; } .facts b { font-size: 1.45rem; }
  .exam { grid-template-columns: 1fr; padding: 20px; gap: 22px; } .exam .dx { font-size: 1.6rem; } .exam .bars { grid-template-columns: 120px 1fr 50px; }
  [data-testid="stMainBlockContainer"] { padding: 3rem 1rem 3rem; }
  .st-key-subnav { display: flex; }
  .db { grid-template-columns: 110px 1fr; } .db .val { grid-column: 2; margin-top: -8px; }
}
@media (prefers-reduced-motion: reduce) {
  .stApp *, .stApp *::before, .stApp *::after { animation: none !important; transition: none !important; }
  .scope .ring { stroke-dashoffset: 0; } .scope .ticks line { opacity: 1; } .scope .core { transform: none; }
}
</style>
"""

def inject_css():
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
                      font=dict(family=FONT_BODY, color=INK, size=13), margin=dict(t=24, l=18, r=22, b=16),
                      legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=12)),
                      hoverlabel=dict(font_family=FONT_BODY, bgcolor="white"), **kw)
    fig.update_xaxes(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE)
    fig.update_yaxes(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE)
    return fig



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


def fact(value: float, label: str, decimals: int = 0, post: str = "") -> str:
    """One headline number that counts up. Values below 1 with decimals are shown as 0.xxx."""
    text = f"{value:.{decimals}f}{post}"
    pre, digits = "", text[:len(text) - len(post)] if post else text
    if "." in digits:
        whole, frac = digits.split(".")
        if frac.startswith("0"):          # a counter cannot show leading zeros: print the number as it is
            return f"<div><b>{text}</b><span>{label}</span></div>"
        pre, digits = whole + ".", frac
    return (f'<div><b><i class="sr">{text}</i><i class="cnt" style="font-style:normal;--to:{int(digits)}" aria-hidden="true" '
            f'data-pre="{pre}" data-post="{post}"></i></b><span>{label}</span></div>')


def facts(*items: str):
    html(f'<div class="facts">{"".join(items)}</div>')


def header(title: str, text: str):
    html(f'<div class="mast slim"><div><h1>{title}</h1><p>{text}</p></div></div>')


def callout(text: str, kind: str = "warn"):
    html(f'<div class="callout {kind}" role="status">{text}</div>')
