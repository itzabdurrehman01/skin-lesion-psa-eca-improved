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

/* slim page header and fact row */
.mast.slim { grid-template-columns: 1fr; padding-bottom: 16px; margin-bottom: 18px; }
.mast.slim h1 { font-size: 2.4rem; margin-bottom: 8px; }
.facts { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0; margin: 8px 0 28px; border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); }
.facts div { padding: 16px 18px 14px 0; }
.facts div + div { padding-left: 18px; border-left: 1px solid var(--rule); }
.facts b { display: block; font-family: 'Young Serif', Georgia, serif; font-weight: 400; font-size: 2rem; line-height: 1.1; color: var(--hema); }
.facts span { font-size: .88rem; color: var(--muted); }

@media (max-width: 760px) {
  .mast { grid-template-columns: 1fr; } .scope { display: none; } .mast h1 { font-size: 2.3rem; }
  .facts { grid-template-columns: 1fr 1fr; } .facts div + div { border-left: 0; padding-left: 0; }
  .db { grid-template-columns: 110px 1fr; } .db .val { grid-column: 2; margin-top: -8px; }
}
@media (prefers-reduced-motion: reduce) {
  .stApp *, .stApp *::before { animation: none !important; transition: none !important; }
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
                      font=dict(family=FONT_BODY, color=INK, size=13), margin=dict(t=16, l=4, r=4, b=4),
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
