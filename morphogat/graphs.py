import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors


def knn_edges(features, k):
    features = np.asarray(features)
    n = len(features)
    if n < 2:
        return np.empty((2, 0), dtype=np.int64)
    count = min(k, n - 1)
    model = NearestNeighbors(n_neighbors=count + 1, metric="euclidean", n_jobs=1)
    indices = model.fit(features).kneighbors(features, return_distance=False)
    edges = []
    for center, neighbors in enumerate(indices):
        selected = [j for j in neighbors if j != center][:count]
        edges.extend((int(j), center) for j in selected)
    forward = np.asarray(edges, dtype=np.int64).T
    return np.unique(np.concatenate([forward, forward[::-1]], axis=1), axis=1)


def build_graphs(transformed, config, include_protein=False):
    graphs = {
        "spatial": knn_edges(transformed["spatial"], config.spatial_k),
        "rna": knn_edges(transformed["rna_pca"], config.rna_k),
    }
    if include_protein:
        if transformed["y"] is None:
            raise ValueError(
                "Protein graph construction requires training protein measurements"
            )
        protein = knn_edges(transformed["y"], config.protein_k)
        graphs["protein"] = np.unique(
            np.concatenate([graphs["spatial"], protein], axis=1), axis=1
        )
    return graphs


def tensor_section(transformed, graph_config, device, include_protein=False):
    graphs = build_graphs(transformed, graph_config, include_protein)
    result = dict(transformed)
    for key in ["x", "y", "f", "mask"]:
        if result[key] is not None:
            result[key] = torch.as_tensor(result[key], device=device)
    result["graphs"] = {
        key: torch.as_tensor(value, dtype=torch.long, device=device)
        for key, value in graphs.items()
    }
    return result


def local_edges(f, valid, xy, pcs):
    ids = np.flatnonzero(valid)
    if len(ids) < 2:
        return np.empty((2, 0), np.int64), np.empty(0, np.float32)
    k = min(32, len(ids) - 1)
    nbr = NearestNeighbors(n_neighbors=k).fit(xy[ids]).kneighbors(return_distance=False)
    source = ids[nbr]

    def distance(x):
        delta = x[source] - x[ids, None, :]
        d = np.sqrt(np.maximum(0, (delta**2).sum(-1)))
        return d / np.maximum(np.median(d, axis=1, keepdims=True), 1e-5)

    cost = 1.5 * distance(f) + distance(pcs) + 0.55 * distance(xy)
    rank = np.argsort(cost, axis=1, kind="stable")[:, :10]
    src = np.take_along_axis(source, rank, axis=1)
    dst = np.broadcast_to(ids[:, None], src.shape)
    score = -np.take_along_axis(cost, rank, axis=1)
    edges = np.stack([src.ravel(), dst.ravel()])
    if (edges[0] == edges[1]).any():
        raise ValueError("Unexpected self-edge")
    return edges, score.astype(np.float32).ravel()


def prepare(v, cfg, device, train, perm=None):
    u = dict(v)
    if not train:
        u["y"] = None
    mask = u["mask"].astype(bool)
    f = np.zeros_like(u["f"])
    if mask.any():
        h = u["f"][mask].copy()
        h = np.clip((h - h.mean(0)) / np.maximum(h.std(0), 0.15), -4, 4)
        if perm is not None:
            h = perm.permutation(h)
        f[mask] = h
    u["f"] = f
    e, a = local_edges(f, mask, u["spatial"], u["rna_pca"])
    g = tensor_section(u, cfg.graph, device, train)
    g["graphs"]["morphology"] = torch.as_tensor(e, dtype=torch.long, device=device)
    g["prior"] = torch.as_tensor(a, device=device)
    if train:
        r = rankdata(u["y"], axis=0, method="average")
        g["target_rank"] = torch.tensor(
            r - r.mean(0), dtype=torch.float32, device=device
        )
    else:
        assert g["y"] is None and "protein" not in g["graphs"]
    return g
