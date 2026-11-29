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
pip install -r requirements.txt
# 1. download realtor-data.csv from Kaggle: "USA Real Estate Dataset" (Ahmed Shahriar Sakib)
python -m gnn_house.main --csv realtor-data.csv --max-rows 100000
# no data yet? smoke test on generated data with the same schema:
python -m gnn_house.main --synthetic 20000
```

Useful flags: `--models mlp gcn sage gat`, `--layers 2|3`, `--k 10`, `--no-nearby-zip` (ablation for the
"nearby-zip edges help sparse areas" claim), `--minibatch` (NeighborLoader, for large graphs; needs
`pyg-lib` or `torch-sparse`), `--tensorboard`. On Colab: `!pip install pyg-lib -f https://data.pyg.org/whl/torch-$(python -c "import torch;print(torch.__version__)").html`.

Outputs go to `results/`: `results.csv|md` (Model | RMSE | MAE | R2, plus RMSE on sparse zips <=5 listings and on
listings with missing size, and % change vs MLP), `loss_curves.png`, `pred_vs_actual.png`, `error_by_state.png`,
`gat_attention.png`.

## Web app (Streamlit)

```bash
streamlit run app.py
```

Sidebar: pick data (generated demo / CSV path / upload), graph and model settings, then **Train & compare**.
Tabs: **Results** (table + best-model cards), **Charts** (loss curves, predicted vs actual, error by state,
GAT attention), **Predict a home** (enter bed/bath/size/zip/state; the home is linked to its nearest listings and
every trained model predicts a price) and **Graph** (stats). Theme colours (MIS 548 slide palette) are in
`.streamlit/config.toml`.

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
