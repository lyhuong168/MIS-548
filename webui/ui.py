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


# ---------------------------------------------------------------- training receipt
MODEL_NAMES = {"mlp": "Baseline, no graph", "gcn": "Graph convolution", "sage": "GraphSAGE", "gat": "Graph attention"}
_CHECK = '<svg class="ico" viewBox="0 0 24 24" style="width:15px;height:15px"><path d="M20 6 9 17l-5-5"/></svg>'


def clock(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}m {s % 60:02d}s" if s >= 60 else f"{s}s"


def _state(state: str) -> str:
    return {"done": f'<span class="rc-st done">{_CHECK}</span>', "run": '<span class="rc-st run"></span>',
            "fail": '<span class="rc-st fail">!</span>'}.get(state, '<span class="rc-st wait"></span>')


def receipt(job: dict, now: float) -> str:
    """job: title, sub, t0, prep [[label, value, state]], models {name: {state, ep, epochs, val, best, secs, note}}.
    state is wait / run / done / fail. Returns the HTML of a paper receipt, one line per step and per model."""
    prep = "".join(f'<div class="rc-line">{_state(s)}<span class="rc-label">{esc(l)}</span>'
                   f'<span class="rc-dots"></span><span class="rc-val">{esc(v)}</span></div>' for l, v, s in job["prep"])
    rows = []
    for n, m in job["models"].items():
        color = MODEL_COLORS.get(n.upper(), "#9c9284")
        pct = 100 if m["state"] == "done" else int(100 * m["ep"] / max(m["epochs"], 1))
        if m["state"] == "wait":
            detail, right = "waiting", "–"
        elif m["state"] == "run":
            detail = f'epoch {m["ep"]}/{m["epochs"]}' + (f' · val {m["val"]:.3f}' if m["val"] is not None else "")
            right = clock(m["secs"])
        elif m["state"] == "done":
            detail = f'best val {m["best"]:.3f} · {m["ep"]} epochs' + (f' · {m["note"]}' if m.get("note") else "")
            right = clock(m["secs"])
        else:
            detail, right = m.get("note", "failed"), "–"
        rows.append(f'<div class="rc-model {m["state"]}" style="--mc:{color}">{_state(m["state"])}'
                    f'<div class="rc-who"><b>{esc(n.upper())}</b><span>{esc(MODEL_NAMES.get(n, ""))}</span></div>'
                    f'<div class="rc-detail">{esc(detail)}<div class="rc-bar"><i style="width:{pct}%"></i></div></div>'
                    f'<div class="rc-time">{esc(right)}</div></div>')
    done = [(n, m) for n, m in job["models"].items() if m["state"] == "done"]
    best = min(done, key=lambda nm: nm[1]["best"]) if done else None
    n_done = len(done)
    total = (f'<div class="rc-line rc-total"><span class="rc-label">Models done</span><span class="rc-dots"></span>'
             f'<span class="rc-val">{n_done} / {len(job["models"])}</span></div>'
             f'<div class="rc-line rc-total"><span class="rc-label">Best val loss</span><span class="rc-dots"></span>'
             f'<span class="rc-val">{esc(f"{best[0].upper()} {best[1]["best"]:.3f}" if best else "–")}</span></div>'
             f'<div class="rc-line rc-total rc-grand"><span class="rc-label">Total time</span><span class="rc-dots"></span>'
             f'<span class="rc-val">{clock(now - job["t0"])}</span></div>')
    foot = job.get("foot", "")
    return (f'<div class="receipt"><div class="rc-head"><div class="rc-brand">{icon("home", 18)} House Price GNN</div>'
            f'<div class="rc-title">{esc(job["title"])}</div><div class="rc-sub">{esc(job["sub"])}</div></div>'
            f'<div class="rc-sep"></div>{prep}<div class="rc-sep"></div>'
            f'<div class="rc-cols"><span>Model</span><span>Progress</span><span>Time</span></div>{"".join(rows)}'
            f'<div class="rc-sep"></div>{total}'
            + (f'<div class="rc-foot">{esc(foot)}</div>' if foot else "") + '</div>')
