"""Build the listing graph: nodes = listings, edges = 'comps' (k-NN) links.

Location comes from the zip-code centroid (lat, lon; see data.zip_location). When `loc` is given,
distance = Euclidean over [loc_weight * loc, house-size features], with loc in degrees (~111 km each):
  * comps edges        : loc_weight 10  -> 0.1 deg (~11 km) costs as much as 1 std of a house feature
  * nearby-zip edges   : loc_weight 1   -> similar homes across a ~100 km area
Without `loc` (e.g. models trained before lat/lon was added) it falls back to the *rank* of the zip
code as a 1-D location proxy: distance over [zip_weight * zip_rank, house-size features].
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


LOC_WEIGHT, NEARBY_LOC_WEIGHT = 10.0, 1.0


def build_graph(x: np.ndarray, y: np.ndarray, zip_rank: np.ndarray, k: int = 10,
                zip_weight: float = 1.0, nearby_zip: bool = True, nearby_weight: float = 0.05,
                nearby_k: int = 5, loc: np.ndarray | None = None, loc_weight: float = LOC_WEIGHT,
                nearby_loc_weight: float = NEARBY_LOC_WEIGHT) -> Data:
    house = x[:, HOUSE_COLS]
    if loc is not None:
        pos, w, nw = np.asarray(loc, dtype=np.float32), loc_weight, nearby_loc_weight
    else:
        pos, w, nw = zip_rank, zip_weight, nearby_weight
    edges = [knn_edges(np.c_[w * pos, house], k)]
    if nearby_zip:
        edges.append(knn_edges(np.c_[nw * pos, house], nearby_k))
    ei = torch.from_numpy(np.concatenate(edges, axis=1)).long()
    ei = to_undirected(ei, num_nodes=len(x))
    # zip_rank / loc are kept so big graphs can be cut into location-contiguous blocks for mini-batch training
    d = Data(x=torch.from_numpy(x), y=torch.from_numpy(y), edge_index=ei,
             zip_rank=torch.from_numpy(np.asarray(zip_rank, dtype=np.float32)))
    if loc is not None:
        d.loc = torch.from_numpy(np.asarray(loc, dtype=np.float32))
    return d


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
