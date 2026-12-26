"""Sample complete ordered index/score outputs; compare to oracle ordered scores."""

import numpy as np

from . import engine


def simulate(h, row, config, n):
    k = int(row["k"])
    s = float(row["selection_scale"])
    t = float(row["release_scale"])
    name = row["method"]
    base = (
        row.get("base_method")
        or {"JG-RNM": "JG", "TG-RNM": "TG", "Laplace-RNM": "Laplace", "GG-RNM": "GG"}[name]
    )
    seed = config["selection_seed_base"] + k
    if base in ("JG", "TG", "GG"):
        idx = engine.indices(h, k, n, s, "gumbel", seed)
    elif base == "Laplace":
        idx = engine._rnm_indices(h, k, n, s, base.lower(), seed)
    else:
        raise ValueError(name)
    rng = np.random.default_rng(config["release_seed_base"] + k)
    if base == "JG":
        mean = h[idx] + engine.excesses(h, idx, s, np.argsort(-h, kind="stable"))
        released = mean + s * (rng.gumbel(size=(n, k)) - np.euler_gamma)
    elif base == "TG":
        released = h[idx] + t * (rng.gumbel(size=(n, k)) - np.euler_gamma)
    elif base == "Laplace":
        released = h[idx] + t * rng.laplace(size=(n, k))
    elif base == "GG":
        released = h[idx] + t * rng.normal(size=(n, k))
    return trace_metrics(h, idx, released)


def trace_metrics(h, idx, released):
    k = idx.shape[1]
    order = np.argsort(-h, kind="stable")
    truth = h[order[:k]]
    prop = np.isin(idx, order[:k]).mean(axis=1)
    mse = np.mean((released - truth[None, :]) ** 2, axis=1)
    return dict(
        indices=idx,
        released_scores=released,
        true_rank_scores=truth,
        selected_true_scores=h[idx],
        prop=prop,
        mse=mse,
        sse=k * mse,
    )
