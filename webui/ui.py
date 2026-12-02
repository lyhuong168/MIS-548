"""Rendering helpers for the Streamlit app: CSS injection, line icons, page headers, KPI tiles, tables.
Styling lives in style.css (beige light theme with a terracotta accent)."""
import html
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
CSS_PATH = HERE / "style.css"
LOGO_PATH = HERE / "logo.png"

# chart colours that read well on the beige canvas (one per model, MLP baseline in neutral gray)
MODEL_COLORS = {"MLP": "#9c9284", "GCN": "#b4532a", "SAGE": "#3d7ea6", "GAT": "#c9962b"}


def inject_css():
    # blank lines end an HTML block in Markdown, so they are stripped
    css = "\n".join(line for line in CSS_PATH.read_text(encoding="utf-8").splitlines() if line.strip())
    st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)


def H(s: str, container=st):
    """Render an HTML block. Lines are stripped so indentation never turns into a code block."""
    container.markdown("\n".join(line.strip() for line in s.splitlines() if line.strip()), unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


# thin outline icons on a 24px grid (Lucide style), coloured by currentColor; no emoji anywhere
ICONS = {
    "home": '<path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z"/><path d="M9 21v-7h6v7"/>',
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3"/><path d="M1 14h6M9 8h6M17 16h6"/>',
    "table": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M3 15h18M9 3v18"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M8 17v-5M13 17V8M18 17v-9"/>',
    "network": '<circle cx="12" cy="5" r="2.5"/><circle cx="5" cy="18" r="2.5"/><circle cx="19" cy="18" r="2.5"/>'
               '<path d="M10.8 7.2 6.2 15.8M13.2 7.2l4.6 8.6M7.5 18h9"/>',
    "tag": '<path d="M12.6 2.6A2 2 0 0 0 11.2 2H4a2 2 0 0 0-2 2v7.2a2 2 0 0 0 .6 1.4l8.7 8.7a2.4 2.4 0 0 0 3.4 0l6.6-6.6a2.4 2.4 0 0 0 0-3.4z"/><circle cx="7.5" cy="7.5" r="1"/>',
    "arrow": '<path d="M7 17 17 7"/><path d="M7 7h10v10"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
}


def icon(name: str, size: int = 20, color: str | None = None) -> str:
    style = f"width:{size}px;height:{size}px" + (f";color:{color}" if color else "")
    return f'<svg class="ico" viewBox="0 0 24 24" style="{style}" aria-hidden="true">{ICONS[name]}</svg>'


def page_header(eyebrow: str, title: str, desc: str, flow=None):
    """flow: list of step labels; a step starting with '!' is highlighted in the accent colour (the step you act on)."""
    steps = ""
    if flow:
        parts = []
        for i, step in enumerate(flow, 1):
            hi = step.startswith("!")
            parts.append(f'<span class="flow-step{" human" if hi else ""}"><span class="flow-n">{i}</span>'
                         f'{esc(step.lstrip("!"))}</span>')
        steps = '<div class="flow">' + '<span class="flow-arrow">→</span>'.join(parts) + "</div>"
    H(f'<div class="ph"><span class="eyebrow">{esc(eyebrow)}</span>'
      f'<div class="ph-title">{esc(title)}</div><div class="ph-desc">{esc(desc)}</div>{steps}</div>')


def section(title: str, container=st):
    container.markdown(f'<div class="section">{esc(title)}</div>', unsafe_allow_html=True)


def kpis(items, container=st, cls: str = ""):
    """items: [(value, label, color_hex)] or [(value, label, color_hex, extra_tile_class)]"""
    tiles = []
    for it in items:
        v, l, c = it[:3]
        extra = it[3] if len(it) > 3 else ""
        tiles.append(f'<div class="kpi-tile {extra}" style="--kc:{c}"><div class="kpi-top"><span class="kpi-dot"></span>'
                     f'<span class="kpi-l">{esc(l)}</span></div><div class="kpi-v">{esc(v)}</div></div>')
    container.markdown(f'<div class="kpis {cls}">' + "".join(tiles) + "</div>", unsafe_allow_html=True)


def table(headers, rows) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    return f'<div class="tbl-wrap"><table class="queue"><tr>{head}</tr>{"".join(rows)}</table></div>'
