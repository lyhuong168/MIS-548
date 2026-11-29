"""Streamlit front end:  streamlit run app.py"""
from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st
import torch

from gnn_house import data as D
from gnn_house.graph import build_graph, graph_stats
from gnn_house.predict import HomePredictor
from gnn_house.report import (attention_example, error_by_state, loss_curves, results_table, scatter)
from gnn_house.train import fit, predict

PURPLE, ORANGE, YELLOW, TEAL = "#6C2BFF", "#FF8A25", "#FFDD60", "#046C68"
st.set_page_config(page_title="House Price GNN", page_icon="🏠", layout="wide")
st.markdown(f"""
<style>
h1, h2, h3 {{ font-weight: 700; }}
.hero {{ border-left: 8px solid {PURPLE}; padding: .2rem 1rem; margin-bottom: 1rem; }}
div[data-testid="stMetric"] {{ background:#353850; border-top: 4px solid {ORANGE}; padding: .8rem 1rem; border-radius: .6rem; }}
.stButton>button[kind="primary"] {{ background:{PURPLE}; border:0; }}
</style>
<div class="hero"><h1 style="margin:0">House Price Prediction with Graph Neural Networks</h1>
<span style="color:{YELLOW}">MIS 548 mid-term · MLP vs GCN vs GraphSAGE vs GAT on Realtor.com listings</span></div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1 · Data")
    src = st.radio("Source", ["Demo (generated)", "CSV path", "Upload CSV"], label_visibility="collapsed")
    csv_path, upload = None, None
    if src == "CSV path":
        csv_path = st.text_input("Path to realtor-data.csv", "realtor-data.csv")
    elif src == "Upload CSV":
        upload = st.file_uploader("realtor-data.csv", type="csv")
    max_rows = st.number_input("Max listings (whole zips sampled)", 2_000, 2_300_000, 20_000, 5_000)

    st.header("2 · Graph")
    k = st.slider("Neighbours per home (k)", 3, 30, 10)
    nearby = st.checkbox("Add nearby-zip edges", True,
                         help="Extra links across neighbouring zips; helps areas with few listings.")

    st.header("3 · Models")
    models = st.multiselect("Compare", ["mlp", "gcn", "sage", "gat"], ["mlp", "gcn", "sage", "gat"],
                            format_func=str.upper)
    layers = st.slider("GNN layers", 1, 3, 2, help="2-3 recommended: more layers over-smooth.")
    hidden = st.select_slider("Hidden size", [32, 64, 128, 256], 128)
    epochs = st.slider("Max epochs", 10, 300, 80)
    seed = st.number_input("Seed", 0, 9999, 0)
    go = st.button("Train & compare", type="primary", width="stretch")


def load_frame() -> pd.DataFrame:
    if src == "Demo (generated)":
        return D.synthetic_frame(int(max_rows), seed=int(seed))
    if src == "CSV path":
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"{csv_path} not found")
        return D.load_csv(csv_path)
    if upload is None:
        raise FileNotFoundError("Upload a CSV first")
    return pd.read_csv(upload, parse_dates=["prev_sold_date"])


def run():
    if not models:
        st.error("Pick at least one model."); return
    torch.manual_seed(int(seed)); np.random.seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with st.status("Preparing data and graph…", expanded=False) as status:
        df = D.sample_by_zip(D.clean(load_frame()), int(max_rows), int(seed))
        split = D.split_indices(len(df), seed=int(seed))
        tab = D.make_features(df, train_idx=split[0])
        data = build_graph(tab.x, tab.y, tab.zip_rank, k=k, nearby_zip=nearby)
        stats = graph_stats(data)
        status.update(label=f"{len(df):,} listings · {stats['edges']:,} edges", state="complete")

    args = SimpleNamespace(hidden=hidden, layers=layers, dropout=0.2, lr=5e-3, wd=1e-5, epochs=epochs,
                           patience=25, minibatch=False, fanout=10, batch_size=2048)
    bar, txt = st.progress(0.0), st.empty()
    trained, hists, preds = {}, {}, {}
    for i, name in enumerate(models):
        def cb(n, ep, tl, vl, i=i):
            bar.progress((i + ep / epochs) / len(models))
            txt.text(f"{n.upper()}  epoch {ep}  train {tl:.3f}  val {vl:.3f}")
        model, hist, ym, ys = fit(name, data, split, args, device, callback=cb)
        trained[name], hists[name] = model, hist
        preds[name] = predict(model, data, split[2], args, device, ym, ys)
    bar.empty(); txt.empty()

    out = tempfile.mkdtemp()
    table = results_table(preds, data, tab.meta, split[2])
    best = table.iloc[table.RMSE.argmin()].Model.lower()
    loss_curves(hists, f"{out}/loss.png")
    scatter(data.y[split[2]].numpy(), preds[best], best, f"{out}/scatter.png")
    error_by_state(preds, data, tab.meta, split[2], f"{out}/state.png")
    att = "gat" in trained and attention_example(trained["gat"], data, tab.meta, split[2], f"{out}/att.png", device)
    st.session_state.run = dict(
        table=table, best=best, stats=stats, out=out, has_att=att is not None and att is not False,
        n=len(df), states=sorted(df.state.unique()), zip_default=int(df.zip_code.median()),
        predictor=HomePredictor(trained, data, tab, split, device, k=k, nearby_zip=nearby))


if go:
    try:
        run()
    except Exception as e:  # show a friendly message instead of a stack trace
        st.error(f"{type(e).__name__}: {e}")

R = st.session_state.get("run")
if R is None:
    st.info("Choose a data source in the sidebar and press **Train & compare**. "
            "Start with the generated demo data to see how it works.")
    st.stop()

tab_res, tab_chart, tab_pred, tab_graph = st.tabs(["Results", "Charts", "Predict a home", "Graph"])

with tab_res:
    t = R["table"]
    base = t[t.Model == "MLP"].RMSE
    c = st.columns(4)
    b = t.loc[t.RMSE.idxmin()]
    c[0].metric("Best model", b.Model)
    c[1].metric("Test RMSE (log price)", f"{b.RMSE:.3f}")
    c[2].metric("Test R²", f"{b.R2:.3f}")
    c[3].metric("vs MLP baseline", b["RMSE vs MLP"] if "RMSE vs MLP" in t else "–")
    st.dataframe(t.round(4), hide_index=True, width="stretch")
    st.caption("RMSE/MAE are on log(price). 'sparse zips' = zips with ≤5 listings; 'size missing' = listings "
               "without house size. Slide target: R² ≥ 0.75 for the best GNN.")
    st.download_button("Download table (CSV)", t.to_csv(index=False), "results.csv", "text/csv")

with tab_chart:
    a, b_ = st.columns(2)
    a.subheader("Training / validation loss"); a.image(f"{R['out']}/loss.png")
    b_.subheader(f"Predicted vs actual ({R['best'].upper()})"); b_.image(f"{R['out']}/scatter.png")
    st.subheader("Error by state"); st.image(f"{R['out']}/state.png")
    if R["has_att"]:
        st.subheader("GAT: which neighbours matter most"); st.image(f"{R['out']}/att.png")

with tab_pred:
    st.write("Describe a home. It is linked to its most similar listings (same / nearby zip) and each trained "
             "model predicts a price from the home **plus its neighbours**.")
    c1, c2, c3 = st.columns(3)
    state = c1.selectbox("State", R["states"])
    zip_code = c2.number_input("Zip code", 0, 99999, R["zip_default"])
    status = c3.selectbox("Status", ["for_sale", "sold", "ready_to_build"])
    c4, c5, c6, c7 = st.columns(4)
    bed, bath = c4.number_input("Bedrooms", 0, 15, 3), c5.number_input("Bathrooms", 0, 15, 2)
    unk = c6.checkbox("House size unknown")
    size = None if unk else c6.number_input("House size (sq ft)", 200, 20000, 1800)
    acre = c7.number_input("Lot (acres)", 0.0, 100.0, 0.25)
    if st.button("Predict price", type="primary"):
        res, comps = R["predictor"].predict(bed, bath, size, acre, state, zip_code, status)
        cols = st.columns(len(res))
        for col, (n, v) in zip(cols, res.items()):
            col.metric(n.upper(), f"${v:,.0f}")
        st.write("Most similar listings used as neighbours:")
        st.dataframe(comps.assign(price=comps.price.map("${:,.0f}".format)).head(15),
                     hide_index=True, width="stretch")

with tab_graph:
    s = R["stats"]
    st.json(s)
    st.write("Nodes are listings; edges link each home to its k most similar homes in the same / nearby zip "
             "codes (and optionally a wider nearby-zip set). Each GNN layer lets a home read from its neighbours, "
             "so 2 layers = neighbours and neighbours' neighbours.")
