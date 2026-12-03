---
title: House Price GNN
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: MIS 548 - house prices with graph neural networks
---

# House Price GNN (MIS 548)

Predicts `log(price)` of a Realtor.com listing from its own features and its neighbourhood with graph neural
networks (GCN, GraphSAGE, GAT), compared against an MLP. The models were trained on all 2,204,194 listings of the
Kaggle "USA Real Estate Dataset"; the saved model (`saved_model/`) is loaded when the app starts.

Training on this page is only for the visitor who runs it; it never replaces the published model.
