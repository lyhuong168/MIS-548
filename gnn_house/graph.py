"""Build the listing graph: nodes = listings, edges = 'comps' (k-NN) links.

Location is only known through zip_code, so we use the *rank* of the zip code as a
1-D location proxy (numerically close zips are usually in the same region).
Distance = Euclidean over [zip_weight * zip_rank, house-size features].
  * comps edges        : large zip weight  -> similar homes in the same / adjacent zip
  * nearby-zip edges   : small zip weight  -> similar homes across a wider range of zips
Only features (never prices) are used, so the graph does not leak the target.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

# indices into Tabular.x that describe the house itself (first columns of make_features)
HOUSE_COLS = slice(0, 4)


def knn_edges(z: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(z) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(z)
    idx = nn.kneighbors(z, return_distance=False)[:, 1:]           # drop self
    src = np.repeat(np.arange(len(z)), k)
    return np.stack([src, idx.reshape(-1)])


def build_graph(x: np.ndarray, y: np.ndarray, zip_rank: np.ndarray, k: int = 10,
                zip_weight: float = 1.0, nearby_zip: bool = True, nearby_weight: float = 0.05,
                nearby_k: int = 5) -> Data:
    house = x[:, HOUSE_COLS]
    edges = [knn_edges(np.c_[zip_weight * zip_rank, house], k)]
    if nearby_zip:
        edges.append(knn_edges(np.c_[nearby_weight * zip_rank, house], nearby_k))
    ei = torch.from_numpy(np.concatenate(edges, axis=1)).long()
    ei = to_undirected(ei, num_nodes=len(x))
    # zip_rank is kept so big graphs can be cut into zip-contiguous blocks for mini-batch training
    return Data(x=torch.from_numpy(x), y=torch.from_numpy(y), edge_index=ei,
                zip_rank=torch.from_numpy(np.asarray(zip_rank, dtype=np.float32)))


def graph_stats(data: Data) -> dict:
    import networkx as nx
    from torch_geometric.utils import to_networkx
    n = data.num_nodes
    deg = torch.bincount(data.edge_index[0], minlength=n).float()
    stats = {"nodes": n, "edges": data.edge_index.size(1) // 2,
             "mean_degree": deg.mean().item(), "isolated": int((deg == 0).sum())}
    if n <= 20000:  # NetworkX is slow beyond this
        g = to_networkx(data, to_undirected=True)
        stats["components"] = nx.number_connected_components(g)
        stats["clustering"] = nx.average_clustering(g)
    return stats
