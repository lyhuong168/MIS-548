# MIS 548 Mid-term: GNNs for house-price prediction

Implements the plan from the mid-term slides: predict `log(price)` of a listing using **both its own
features and its neighbourhood** ("comps") with Graph Neural Networks, compared against a no-graph MLP.

| Slide | Where |
|---|---|
| Data set (USA Real Estate, Realtor.com, 2.2M x 12) | `gnn_house/data.py` |
| Graph building (k-NN edges, nearby-zip edges, NetworkX stats) | `gnn_house/graph.py` |
| MLP baseline, GCN, GraphSAGE, GAT (2-3 layers) | `gnn_house/models.py` |
| Training, NeighborLoader mini-batches, TensorBoard | `gnn_house/train.py` |
| Results table, loss curves, scatter, error by state, GAT attention | `gnn_house/report.py` |

## Run

```bash
py -m pip install -r requirements.txt
# 1. download realtor-data.csv from Kaggle: "USA Real Estate Dataset" (Ahmed Shahriar Sakib)
#    and put it in this folder (next to app.py)
py -m gnn_house.main --csv realtor-data.csv --max-rows 100000
# no data yet? smoke test on generated data with the same schema:
py -m gnn_house.main --synthetic 20000
```

Windows: use `py` as above (plain `python` may open the Microsoft Store instead). Mac/Linux: use `python3`.
Run from this folder (the one containing `gnn_house/`), not from inside `gnn_house/`.

Useful flags: `--models mlp gcn sage gat`, `--layers 2|3`, `--k 10`, `--no-nearby-zip` (ablation for the
"nearby-zip edges help sparse areas" claim), `--minibatch` (NeighborLoader, for large graphs; needs
`pyg-lib` or `torch-sparse`), `--tensorboard`. On Colab: `!pip install pyg-lib -f https://data.pyg.org/whl/torch-$(python -c "import torch;print(torch.__version__)").html`.

Outputs go to `results/`: `results.csv|md` (Model | RMSE | MAE | R2, plus RMSE on sparse zips <=5 listings and on
listings with missing size, and % change vs MLP), `loss_curves.png`, `pred_vs_actual.png`, `error_by_state.png`,
`gat_attention.png`.

## Web app (Streamlit)

Windows: double-click **`run.bat`** (installs missing packages the first time, then opens the app).
Mac/Linux: `sh run.sh`. Or from a terminal in this folder:

```bash
py -m streamlit run app.py          # Windows (plain `python` / `streamlit` may not be on PATH)
python3 -m streamlit run app.py     # Mac/Linux
```

Pages (top bar): **Overview** (what the app does), **Train** (data source: generated demo / CSV path / upload;
graph and model settings; **Train & compare**), **Results** (best-model tiles, full table, graph stats),
**Charts** (loss curves, predicted vs actual, error by state, GAT attention) and **Predict** (enter
bed/bath/size/zip/state; the home is linked to its nearest listings and every trained model predicts a price).

Look: beige light theme with a terracotta accent (layout from the MIS 552 apps). Styles live in `webui/style.css`, layout helpers and line
icons in `webui/ui.py`, base colours in `.streamlit/config.toml`; `py webui/make_logo.py` redraws the tab icon.

## Design notes

* **Target**: `log1p(price)`, rows with price outside $10k-$20M dropped; metrics are on the log scale.
* **No leakage**: price is never a feature, and edges are built from features only. Split is random 70/15/15;
  imputation medians and scaling are fit on the training nodes only.
* **Location**: the dataset has no lat/lon, so the dense *rank of the zip code* is a 1-D location proxy.
  Edges = k nearest listings in `[zip_rank, bed, bath, acre_lot, house_size]` (same / adjacent zip, similar home),
  plus a second, location-relaxed k-NN set ("nearby zips") that connects thin zips to wider surroundings.
* **Missing data**: missing numeric values are median-imputed with explicit `*_missing` indicators, so neighbours
  can compensate for them.
* **Subsampling**: `--max-rows` samples *whole zip codes*, keeping local listing density realistic.
* The slides' targets (R2 >= 0.75, "[X]% lower RMSE") are goals, not results: run on the real CSV to see
  whether they are met. The synthetic data is only for testing the code.
