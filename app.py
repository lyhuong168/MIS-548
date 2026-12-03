"""Streamlit front end:  py -m streamlit run app.py   (or double-click run.bat)"""
from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st
import torch

from gnn_house import data as D
from gnn_house import report, store
from gnn_house.graph import build_graph, graph_stats
from gnn_house.predict import HomePredictor
from gnn_house.report import (attention_example, error_by_state, loss_curves, results_table, scatter)
from gnn_house.train import PART_SIZE, PARTITION_AT, fit, predict
from webui import ui
from webui.ui import H, esc

st.set_page_config(page_title="House Price GNN", page_icon=str(ui.LOGO_PATH), layout="wide",
                   initial_sidebar_state="collapsed")
ui.inject_css()
report.use_app_theme(ui.MODEL_COLORS)
S = st.session_state

def find_local_csv() -> str | None:
    """The Kaggle file next to app.py, whatever the download named it (e.g. realtor-data.zip.csv)."""
    here = os.path.dirname(os.path.abspath(__file__))
    names = sorted(n for n in os.listdir(here) if n.lower().startswith("realtor") and n.lower().endswith(".csv"))
    return os.path.join(here, names[0]) if names else None


# Training settings live on the Train page. Streamlit drops a widget's value when its page is not drawn,
# so the values are copied back into session state on every run to keep them while you browse.
# Defaults are seeded here once and the widgets take no value= of their own.
# On a shared host (Hugging Face Space: SPACE_ID is set) every visitor sees the same saved model, so a visitor's
# training run stays in their own session and never replaces it; there is no local CSV there either.
ON_HOST = bool(os.environ.get("SPACE_ID"))
LOCAL_CSV = None if ON_HOST else find_local_csv()
SOURCES = ["Demo (generated)", "Upload file"] if ON_HOST else ["Demo (generated)", "CSV path", "Upload file"]
CFG = {"src": "CSV path" if LOCAL_CSV else "Demo (generated)", "csv_path": LOCAL_CSV or "realtor-data.csv",
       "max_rows": 20_000, "k": 10, "nearby": True,
       "models": ["mlp", "gcn", "sage", "gat"], "layers": 2, "hidden": 128, "epochs": 80, "seed": 0,
       "save_model": not ON_HOST}
for key, default in CFG.items():
    S[key] = S[key] if key in S else default
S.setdefault("page", "overview")
PAGES = {"overview": "Overview", "train": "Train", "results": "Results", "charts": "Charts", "predict": "Predict"}


def when(stamp) -> str:
    """'YYYY-MM-DD HH:MM' in this computer's time zone (a model trained on Colab is stamped in UTC)."""
    import datetime as dt
    try:
        t = dt.datetime.fromisoformat(str(stamp))
    except ValueError:
        return str(stamp)[:16].replace("T", " ")
    return (t.astimezone() if t.tzinfo else t).strftime("%Y-%m-%d %H:%M")


def go_to(page: str):
    S["page"] = page


# Uploads are written to a temp file and remembered by path, because Streamlit clears a file_uploader's
# value as soon as its page is not drawn (e.g. while you look at Results).
def save_upload():
    f = S.get("uploader")
    if f is None:
        return
    folder = tempfile.mkdtemp(prefix="upload_")
    path = os.path.join(folder, os.path.basename(f.name))
    with open(path, "wb") as out:
        out.write(f.getbuffer())
    S["upload_path"], S["upload_name"] = path, f.name


def clear_upload():
    S.pop("upload_path", None); S.pop("upload_name", None)


@st.cache_data(max_entries=2, show_spinner="Reading the uploaded file…")
def read_upload(path: str) -> pd.DataFrame:
    return D.load_file(path)


# The last trained run is saved here and loaded when the app starts, so visitors see results without training.
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_model")


def saved_stamp() -> str:
    """Changes whenever a new model is saved, which makes the cache below load the new one."""
    meta = os.path.join(SAVE_DIR, "meta.json")
    return str(os.path.getmtime(meta)) if os.path.exists(meta) else ""


@st.cache_resource(max_entries=1, show_spinner="Loading the saved model…")
def load_saved(stamp: str) -> dict:
    return store.load_run(SAVE_DIR)  # loaded once per server and shared by every visitor (read-only)


if "run" not in S and store.has_saved(SAVE_DIR):
    try:
        S["run"] = load_saved(saved_stamp())
    except Exception as e:  # e.g. saved with an older version of the code: the app still opens
        S["_load_error"] = f"{type(e).__name__}: {e}"
R = S.get("run")

# =====================================================================================  top bar
with st.container(key="topbar"):  # sticky header (see style.css: .st-key-topbar)
    tb1, tbnav, tbright = st.columns([1, 1.6, 1], vertical_alignment="center")
    tb2, tb3 = tbright.columns([1.4, 1.0], vertical_alignment="center")
with tb1:
    H(f'<div class="brand"><div class="brand-mark">{ui.icon("home", 18)}</div>'
      '<div class="brand-name">House Price GNN</div></div>')
with tbnav:
    # The nav keeps one key so it is never rebuilt; only this style block changes, and the underline glides.
    H(f"<style>.st-key-navbar .st-key-nav_{S['page']} button {{ border-bottom-color: var(--accent) !important; }}"
      f".st-key-navbar .st-key-nav_{S['page']} .stButton button p {{ color: var(--ink) !important; }}</style>")
    with st.container(horizontal=True, horizontal_alignment="center", vertical_alignment="center", key="navbar"):
        for page, label in PAGES.items():
            st.button(label, key=f"nav_{page}", on_click=go_to, args=(page,))
with tb2:
    if R:
        status, color = f"{len(R['table'])} models · {R['n']:,} listings", "#b4532a"
    else:
        status, color = "No models trained yet", "#9c9284"
    H(f'<div class="mode-status"><span class="dot" style="background:{color}"></span>{esc(status)}</div>')
with tb3:
    st.button("Train models", key="topbar_train", type="primary", width="stretch", on_click=go_to, args=("train",))

PAGE = S["page"]
# Back to the top on a page change. The frame is always drawn and only reloads when PAGE changes, so the
# layout never shifts; the jump is instant and hidden by the page fade-in.
with st.container(key="scrolltop"):
    st.iframe(f"""<script>/* {PAGE} */
    const d = window.parent.document;
    for (const sel of ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]', 'section.main', '.main']) {{
      const el = d.querySelector(sel); if (el) el.scrollTo({{top: 0, behavior: 'instant'}});
    }}
    window.parent.scrollTo({{top: 0, behavior: 'instant'}});
    </script>""", height=1)


def need_run():
    """Shown on result pages before anything has been trained."""
    with st.container(border=True):
        H('<div class="card-title">No models trained yet</div>'
          '<div class="muted">Pick a data source and settings on the Train page, then press '
          '<b>Train &amp; compare</b>. The generated demo data runs in about a minute.</div>')
        st.button("Go to Train", key=f"need_{PAGE}", type="primary", on_click=go_to, args=("train",))


with st.container(key=f"page_{PAGE}"):  # one fade-in per page switch (style.css: st-key-page_)
    # =====================================================================================  OVERVIEW
    if PAGE == "overview":
        if R:
            b = R["table"].loc[R["table"].RMSE.idxmin()]
            stats = [(f"{R['n']:,}", "listings in the last run"), (f"{R['stats']['edges']:,}", "graph edges linking similar homes"),
                     (b.Model, "best model on the test set"), (f"{b.R2:.3f}", "best test R² (log price)")]
        else:
            stats = [("4", "models compared: an MLP baseline and three GNNs"), ("10", "similar homes linked to each listing"),
                     ("2–3", "GNN layers (more layers over-smooth)"), ("0.75", "R² target for the best GNN")]
        stat_html = "".join(f'<div class="stat"><div class="stat-v">{esc(v)}</div><div class="stat-l">{esc(l)}</div></div>'
                            for v, l in stats)
        H(f"""<div class="hero"><div class="hero-main">
        <h1>Price A Home From<br>Its <span class="hero-pill">{ui.icon("home", 40)}</span> Neighbours</h1>
        <div class="hero-sub">Each Realtor.com listing becomes a node linked to its most similar homes in the same and
        nearby zip codes. Graph neural networks read those neighbours; a plain MLP does not. Which one prices better?</div>
        <div class="hero-cta"><a class="btn-accent" href="#pages">Get started</a>
        <a class="btn-link" href="#how">How the graph works <span class="circle">{ui.icon("arrow", 15)}</span></a></div>
        </div>
        <div class="stats">{stat_html}</div></div>""")

        H('<div class="sec-head" id="pages"><span class="eyebrow">The App</span>'
          '<h2>Train, Compare, Then Price A New Home</h2></div>')
        FEATURES = [
            ("train", "sliders", "01", "Train & compare",
             "Pick demo data or the Kaggle CSV, set the graph (k neighbours, nearby-zip edges) and train MLP, GCN, "
             "GraphSAGE and GAT side by side.", "Start here"),
            ("results", "table", "02", "Results",
             "RMSE, MAE and R² on the test set, plus error on sparse zips and on listings with no house size, "
             "and the graph's own statistics.", "Scores"),
            ("charts", "chart", "03", "Charts",
             "Loss curves, predicted vs actual, error by state, and which neighbours GAT pays the most "
             "attention to.", "Figures"),
            ("predict", "tag", "04", "Predict a home",
             "Describe a home; it is linked to its closest listings and every trained model prices it from the "
             "home plus its neighbours.", "Try it"),
        ]
        for col, (n, (page, ic, num, title, body, foot)) in zip(st.columns(4, gap="medium"), enumerate(FEATURES)):
            with col:
                with st.container(key=f"featcard_{n}"):
                    H(f'<div class="feat{" feat-dark" if n == 0 else ""}"><div class="feat-top"><div class="feat-ic">{ui.icon(ic, 26)}</div>'
                      f'<span class="feat-num">{num}</span></div>'
                      f'<div class="feat-title">{esc(title)}</div><div class="feat-body">{esc(body)}</div>'
                      f'<div class="feat-foot"><div class="feat-for">{esc(foot)}</div>'
                      f'<span class="feat-open">Open page {ui.icon("arrow", 13)}</span></div></div>')
                    st.button(f"Open {title}", key=f"open_{n}", on_click=go_to, args=(page,), width="stretch")

        H('<div class="sec-head" id="how"><span class="eyebrow">How The Graph Works</span>'
          '<h2>Homes Learn From Their Comparable Listings</h2></div>')
        rows = [
            ("Nodes", "One node per listing: bedrooms, bathrooms, house size (with a missing flag), lot size, status, "
                      "state and zip features. The target is log(price)."),
            ("Edges", "Each home links to its <b>k</b> most similar homes in the same or adjacent zip codes; optional "
                      "nearby-zip edges reach further, which helps areas with few listings."),
            ("Layers", "Each GNN layer lets a home read from its neighbours, so 2 layers see neighbours and neighbours' "
                       "neighbours. More than 3 tends to blur every home towards the same price."),
            ("Models", "<b>MLP</b> ignores the graph (baseline). <b>GCN</b> averages neighbours, <b>GraphSAGE</b> "
                       "samples and aggregates them, <b>GAT</b> learns how much each neighbour matters."),
        ]
        H(ui.table(["Part", "What it means"], [f"<tr><td><b>{a}</b></td><td>{b_}</td></tr>" for a, b_ in rows]))

    # =====================================================================================  TRAIN
    if PAGE == "train":
        ui.page_header("Train", "Train & Compare Models",
                       "Choose the data, how homes are linked, and which models to train. Every model sees the same "
                       "train / validation / test split, so the scores are directly comparable.",
                       ["Pick data", "Build the graph", "Choose models", "!Train & compare"])
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1.container(border=True, key="card_data"):
            ui.section("1 · Data")
            src = st.radio("Source", SOURCES, key="src")
            csv_path = None
            if src == "CSV path":
                csv_path = st.text_input("Path to realtor-data.csv", key="csv_path")
            elif src == "Upload file":
                if S.get("upload_path"):
                    H(f'<div class="muted">Using <b>{esc(S["upload_name"])}</b></div>')
                    st.button("Remove file", key="upload_remove", icon=":material/close:", on_click=clear_upload)
                else:
                    st.file_uploader("Listings file (CSV, ZIP, Excel or Parquet)", type=D.UPLOAD_TYPES,
                                     key="uploader", on_change=save_upload,
                                     help="Needs columns: " + ", ".join(D.REQUIRED) + " (prev_sold_date optional).")
            max_rows = st.number_input("Max listings (whole zips sampled)", 2_000, 2_300_000, step=5_000, key="max_rows",
                                       help="Whole zip codes are sampled until about this many listings. "
                                            "Set it above your row count to use every listing.")
            if max_rows > PARTITION_AT:
                H(f'<div class="muted">Big graph: models train in blocks of {PART_SIZE:,} listings '
                  f'(about {-(-int(max_rows) // PART_SIZE)} steps per epoch), so memory stays low and 10–20 epochs '
                  'are usually enough. With all ~2M listings one epoch takes roughly 10 s (MLP), 25 s (SAGE), 40 s (GCN) '
                  'and 65 s (GAT) on a laptop CPU, so about 45 minutes for all four models at 20 epochs.</div>')
        with c2.container(border=True, key="card_graph"):
            ui.section("2 · Graph")
            k = st.slider("Neighbours per home (k)", 3, 30, key="k")
            nearby = st.checkbox("Add nearby-zip edges", key="nearby",
                                 help="Extra links across neighbouring zips; helps areas with few listings.")
            H('<div class="muted">Larger <b>k</b> gives each home more comparables but also more noise.</div>')
        with c3.container(border=True, key="card_models"):
            ui.section("3 · Models")
            models = st.multiselect("Compare", ["mlp", "gcn", "sage", "gat"],
                                    format_func=str.upper, key="models")
            layers = st.slider("GNN layers", 1, 3, key="layers", help="2-3 recommended: more layers over-smooth.")
            hidden = st.select_slider("Hidden size", [32, 64, 128, 256], key="hidden")
            e1, e2 = st.columns(2)
            epochs = e1.number_input("Max epochs", 10, 300, step=10, key="epochs")
            seed = e2.number_input("Seed", 0, 9999, key="seed")
            if ON_HOST:
                save_model = False
                H('<div class="muted">Online, a training run is only for you: the published model stays for '
                  'everyone else, and reloading the page brings it back.</div>')
            else:
                save_model = st.checkbox("Save as the app's model", key="save_model",
                                         help="The app loads the saved model when it starts, so results and price "
                                              "predictions are ready without training. Replaces the previous one.")

        if src == "Upload file" and S.get("upload_path"):
            with st.container(border=True):
                try:
                    up = read_upload(S["upload_path"])
                except Exception as e:
                    st.error(f"Can't use {S['upload_name']}: {e}", icon=":material/error:")
                else:
                    ui.section(f"Uploaded data · {len(up):,} rows · {up.zip_code.nunique():,} zips · "
                               f"{up.state.nunique():,} states")
                    if len(up) > max_rows:
                        st.info(f"Only about {int(max_rows):,} of {len(up):,} rows will be used. Raise "
                                "**Max listings** to train on more.", icon=":material/info:")
                    st.dataframe(up.head(10), hide_index=True, width="stretch")

        def load_frame() -> pd.DataFrame:
            if src == "Demo (generated)":
                return D.synthetic_frame(int(max_rows), seed=int(seed))
            if src == "CSV path":
                if not os.path.exists(csv_path):
                    raise FileNotFoundError(f"{csv_path} not found. Put realtor-data.csv next to app.py or give the full path.")
                return D.load_csv(csv_path)
            if not S.get("upload_path"):
                raise FileNotFoundError("Upload a file first")
            return read_upload(S["upload_path"])

        def run():
            S.pop("run", None)  # free the previous run's graph and models before building a new one
            if not ON_HOST:  # locally, also drop the cached saved model while training (frees its memory);
                load_saved.clear()  # online it is shared by every visitor, so it stays
            import gc; gc.collect()
            torch.manual_seed(int(seed)); np.random.seed(int(seed))
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            import datetime as dt, time
            # a receipt with one line per step and per model, redrawn as training goes
            job = {"title": "Training receipt", "t0": time.time(),
                   "sub": f"{dt.datetime.now():%Y-%m-%d %H:%M} · {src.split(' (')[0]} · {device.type.upper()} · seed {int(seed)}",
                   "prep": [["Read and clean the data", "working…", "run"], ["Build the graph", "waiting", "wait"]],
                   "models": {n: {"state": "wait", "ep": 0, "epochs": int(epochs), "val": None, "best": None, "secs": 0.0}
                              for n in models}}
            slip, last = st.empty(), [0.0]

            def show(force=False):
                if force or time.time() - last[0] > 0.3:  # at most ~3 redraws a second
                    last[0] = time.time(); H(ui.receipt(job, time.time()), slip)

            show(True)
            df = D.sample_by_zip(D.clean(load_frame()), int(max_rows), int(seed))
            split = D.split_indices(len(df), seed=int(seed))
            tab = D.make_features(df, train_idx=split[0])
            job["prep"][0][1:] = [f"{len(df):,} listings · {df.zip_code.nunique():,} zips", "done"]
            job["prep"][1][1:] = ["working…", "run"]; show(True)
            data = build_graph(tab.x, tab.y, tab.zip_rank, k=k, nearby_zip=nearby)
            stats = graph_stats(data)
            job["prep"][1][1:] = [f"{stats['edges']:,} edges · k = {k}", "done"]; show(True)

            args = SimpleNamespace(hidden=hidden, layers=layers, dropout=0.2, lr=5e-3, wd=1e-5, epochs=int(epochs),
                                   patience=25, minibatch=False, fanout=10, batch_size=2048)
            trained, hists, preds = {}, {}, {}
            for name in models:
                m, t0 = job["models"][name], time.time()
                m["state"] = "run"; show(True)

                def cb(n, ep, tl, vl, m=m, t0=t0):
                    m.update(ep=ep, val=vl, secs=time.time() - t0)
                    m["best"] = vl if m["best"] is None else min(m["best"], vl)
                    show()
                try:
                    model, hist, ym, ys = fit(name, data, split, args, device, callback=cb)
                except Exception as e:
                    m.update(state="fail", note=f"{type(e).__name__}"); show(True)
                    raise
                trained[name], hists[name] = model, hist
                preds[name] = predict(model, data, split[2], args, device, ym, ys)
                m.update(state="done", secs=time.time() - t0,
                         note="stopped early" if m["ep"] < args.epochs else "")
                show(True)
            job["foot"] = "All models scored on the same test listings · see Results"
            show(True)

            out = tempfile.mkdtemp()
            table = results_table(preds, data, tab.meta, split[2])
            best = table.iloc[table.RMSE.argmin()].Model.lower()
            loss_curves(hists, f"{out}/loss.png")
            scatter(data.y[split[2]].numpy(), preds[best], best, f"{out}/scatter.png")
            error_by_state(preds, data, tab.meta, split[2], f"{out}/state.png")
            att = "gat" in trained and attention_example(trained["gat"], data, tab.meta, split[2], f"{out}/att.png", device)
            has_att = att is not None and att is not False
            source = {"Demo (generated)": "generated demo data", "CSV path": os.path.basename(str(csv_path)),
                      "Upload file": S.get("upload_name", "uploaded file")}[src]
            run_info = dict(trained_at=__import__("datetime").datetime.now().isoformat(timespec="seconds"),
                            source=source, saved=False)
            if save_model:
                with st.spinner("Saving the model so the app opens with it next time…"):
                    store.save_run(SAVE_DIR, models=trained, data=data, tab=tab, split=split, table=table,
                                   stats=stats, charts_dir=out, best=best, has_att=has_att, source=source,
                                   cfg=dict(hidden=hidden, layers=layers, dropout=args.dropout, k=k, nearby=nearby,
                                            epochs=int(epochs), seed=int(seed), max_rows=int(max_rows)))
                run_info["saved"] = True
            S["run"] = dict(
                table=table, best=best, stats=stats, out=out, has_att=has_att, receipt=ui.receipt(job, time.time()),
                n=len(df), states=sorted(df.state.unique()), zip_default=int(df.zip_code.median()),
                predictor=HomePredictor(trained, data, tab, split, device, k=k, nearby_zip=nearby), **run_info)

        st.write("")
        if st.button("Train & compare", type="primary", icon=":material/play_arrow:", disabled=not models,
                     help=None if models else "Pick at least one model"):
            try:
                run()
            except Exception as e:  # show a friendly message instead of a stack trace
                st.error(f"{type(e).__name__}: {e}", icon=":material/error:")
            else:
                S["page"] = "results"
                st.rerun()  # one extra pass after a long run is negligible
        if R:
            H(f'<div class="muted" style="margin-top:10px">Current model: {len(R["table"])} models on {R["n"]:,} '
              f'listings ({esc(R.get("source", ""))}), trained {esc(when(R.get("trained_at", "")))}'
              f'{" and saved" if R.get("saved") else ", not saved"}. '
              f'{"Training here shows your run instead (only for you)." if ON_HOST else "Training again replaces it."}</div>')
        if R and R.get("receipt"):
            H(R["receipt"])
        if S.get("_load_error"):
            st.warning(f"The saved model could not be loaded ({S['_load_error']}). Train again to replace it.",
                       icon=":material/warning:")

    # =====================================================================================  RESULTS
    if PAGE == "results":
        ui.page_header("Results", "How Well Each Model Prices Homes",
                       "Scores on the held-out test listings. RMSE and MAE are on log(price), so 0.10 is roughly a 10% "
                       "error. Lower is better; R² closer to 1 is better.")
        if not R:
            need_run()
        else:
            if R.get("trained_at"):
                H(f'<div class="muted" style="margin:-8px 0 6px 0">Model trained '
                  f'{esc(when(R["trained_at"]))} on {R["n"]:,} listings from '
                  f'{esc(R.get("source", ""))}{" · loaded from the saved model" if R.get("out") == SAVE_DIR else ""}.</div>')
            t = R["table"]
            b = t.loc[t.RMSE.idxmin()]
            ui.kpis([(b.Model, "Best model", "#b4532a", "best-tile"),
                     (f"{b.RMSE:.3f}", "Test RMSE (log price)", "#3d7ea6"),
                     (f"{b.R2:.3f}", "Test R²", "#7d6ba8"),
                     (b["RMSE vs MLP"] if "RMSE vs MLP" in t else "–", "vs MLP baseline", "#c9962b")])
            ui.section("All models")
            st.dataframe(t.round(4), hide_index=True, width="stretch")
            st.caption("'Sparse zips' = zips with 5 or fewer listings; 'size missing' = listings without a house size. "
                       "Slide target: R² ≥ 0.75 for the best GNN.")
            st.download_button("Download table (CSV)", t.to_csv(index=False), "results.csv", "text/csv",
                               icon=":material/download:")

            s = R["stats"]
            ui.section("The graph")
            items = [(f"{s['nodes']:,}", "Nodes (listings)", "#b4532a"), (f"{s['edges']:,}", "Edges", "#3d7ea6"),
                     (f"{s['mean_degree']:.1f}", "Mean degree", "#7d6ba8"), (f"{s['isolated']:,}", "Isolated homes", "#c0443a")]
            if "components" in s:
                items += [(f"{s['components']:,}", "Connected parts", "#c9962b"), (f"{s['clustering']:.3f}", "Clustering", "#9c9284")]
            ui.kpis(items)
            H('<div class="muted">Nodes are listings; edges link each home to its k most similar homes in the same or '
              'nearby zip codes. Each GNN layer lets a home read from its neighbours, so 2 layers = neighbours and '
              "neighbours' neighbours.</div>")

    # =====================================================================================  CHARTS
    if PAGE == "charts":
        ui.page_header("Charts", "Training And Errors At A Glance",
                       "How each model learned, how close its predictions are, where it struggles, and which neighbours "
                       "the attention model relies on.")
        if not R:
            need_run()
        else:
            with st.container(border=True):
                ui.section("Training / validation loss"); st.image(f"{R['out']}/loss.png")
            a, b_ = st.columns([1, 2], gap="medium")
            with a.container(border=True, key="card_scatter"):
                ui.section(f"Predicted vs actual ({R['best'].upper()})"); st.image(f"{R['out']}/scatter.png")
            with b_.container(border=True, key="card_state"):
                ui.section("Error by state"); st.image(f"{R['out']}/state.png")
            if R["has_att"]:
                with st.container(border=True):
                    ui.section("GAT: which neighbours matter most")
                    g1, g2 = st.columns([1.2, 1], gap="large", vertical_alignment="center")
                    g1.image(f"{R['out']}/att.png")
                    H("""<div class="card-title">How to read it</div>
                    <div class="muted">The terracotta node is one test home; the sand-coloured nodes are the listings it is linked to,
                    with their sale prices. A thicker edge means GAT gave that neighbour more weight when pricing the
                    home (last layer, averaged over attention heads).<br><br>Neighbours with similar prices and thick
                    edges are a good sign: the model is leaning on the most comparable listings.</div>""", g2)

    # =====================================================================================  PREDICT
    if PAGE == "predict":
        ui.page_header("Predict", "Price A New Home",
                       "Describe a home. It is linked to its most similar listings (same or nearby zip) and each trained "
                       "model predicts a price from the home plus its neighbours.",
                       ["Describe the home", "Link to similar listings", "!Compare model prices"])
        if not R:
            need_run()
        else:
            # A form: editing a field does not rerun the app (no round trip to the server per keystroke);
            # only "Predict price" does. The last prediction is kept while you visit other pages.
            with st.form("predict_form", border=True):
                c1, c2, c3 = st.columns(3)
                meta = R["predictor"].tab.meta  # default to the state the default zip code is in
                in_zip = meta.state[meta.zip_code == R["zip_default"]]
                st_idx = R["states"].index(in_zip.mode()[0]) if len(in_zip) and in_zip.mode()[0] in R["states"] else 0
                state = c1.selectbox("State", R["states"], index=st_idx)
                zip_code = c2.number_input("Zip code", 0, 99999, R["zip_default"])
                status = c3.selectbox("Status", ["for_sale", "sold", "ready_to_build"])
                c4, c5, c6, c7 = st.columns(4)
                bed, bath = c4.number_input("Bedrooms", 0, 15, 3), c5.number_input("Bathrooms", 0, 15, 2)
                size_in = c6.number_input("House size (sq ft)", 200, 20000, 1800)
                acre = c7.number_input("Lot (acres)", 0.0, 100.0, 0.25)
                unk = c6.checkbox("House size unknown", help="Predict without a house size (the model then relies "
                                                             "more on the neighbours).")
                go = st.form_submit_button("Predict price", type="primary", icon=":material/sell:")
            if go:
                S["pred"] = (id(R), *R["predictor"].predict(bed, bath, None if unk else size_in, acre, state,
                                                             zip_code, status))
            if S.get("pred") and S["pred"][0] == id(R):  # only a prediction made with the current model
                _, res, comps = S["pred"]
                ui.section("Predicted price by model")
                ui.kpis([(f"${v:,.0f}", n.upper(), ui.MODEL_COLORS.get(n.upper(), "#9c9284"),
                          "price-tile" + (" best-tile" if n == R["best"] else "")) for n, v in res.items()])
                ui.section("Most similar listings used as neighbours")
                st.dataframe(comps.assign(price=comps.price.map("${:,.0f}".format)).head(15),
                             hide_index=True, width="stretch")


# =====================================================================================  footer
H("""<div class="footer">
<div><b>House Price GNN</b> &middot; MIS 548 mid-term &middot; MLP vs GCN vs GraphSAGE vs GAT</div>
<div>Data: Kaggle USA Real Estate Dataset (Realtor.com) or generated demo listings</div>
</div>""")
