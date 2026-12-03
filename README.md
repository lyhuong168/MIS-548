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

**Saved model**: with *Save as the app's model* ticked (default), a finished training run is written to
`saved_model/` (models, graph, results, charts) and loaded automatically when the app starts, so visitors see
results and can price homes without training. Training again replaces it; delete the folder to start empty.
For the full ~2M-row file the folder is about 0.9 GB and loads in about 10 s, so it is git-ignored.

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
* **Location**: the dataset has no lat/lon, so each listing gets the centroid of its zip code from
  `gnn_house/zip_latlon.csv.gz` (42,788 US zips; `data.zip_location`; a zip missing from the table gets its
  state's mean position). Position = `[lat, lon*cos(lat)]` in degrees, used two ways: as two standardised input
  features for every model (the MLP too, so the comparison stays fair), and as the map for the graph.
  Edges = k nearest listings in `[10*position, bed, bath, acre_lot, house_size]` (about 11 km costs as much as one
  standard deviation of a house feature), plus a second, wider k-NN set (`1*position`, about 100 km) that connects
  thin zips to their surroundings. All homes in one zip share a point, so this fixes neighbours *between* zips, not
  within a zip. Big graphs are cut into blocks along a Z-order curve of the position (about 8% of edges cross blocks,
  versus 65% if blocks were cut by zip number). `--no-latlon` restores the old behaviour (zip-rank edges, no lat/lon
  features) for an ablation; `--loc-weight` changes the 10. Models saved before this change still load and predict.
* **Missing data**: missing numeric values are median-imputed with explicit `*_missing` indicators, so neighbours
  can compensate for them.
* **Subsampling**: `--max-rows` samples *whole zip codes*, keeping local listing density realistic.
* **Big graphs** (more than 150,000 listings, e.g. the full ~2M-row file): training switches automatically to
  block mini-batches (Cluster-GCN). Listings are ordered by zip code (and, inside a zip, by house features), cut
  into blocks of 50,000, and each optimiser step uses one block's subgraph. This needs no extra libraries and keeps
  memory low; full-batch GCN/GAT on 2M listings needed over 20 GB. Validation during training uses edges inside
  each block; the final test predictions, new-home prices and the GAT attention chart add each node's full
  neighbourhood back, so they equal a full-graph pass. Settings: `train.PARTITION_AT`, `train.PART_SIZE`.
* The slides' targets (R2 >= 0.75, "[X]% lower RMSE") are goals, not results: run on the real CSV to see
  whether they are met. The synthetic data is only for testing the code.
