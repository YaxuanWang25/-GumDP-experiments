"""Draw ordered index-score pairs for the four methods in Figure R1."""

import numpy as np


def select(h, k, n, scale, method, seed):
    """Use Gumbel top-k or repeated Laplace maximization, in batches of 100."""
    rng = np.random.default_rng(seed)
    indices = np.empty((n, k), dtype=np.int32)
    for start in range(0, n, 100):
        batch = indices[start : start + 100]
        rows = np.arange(len(batch))
        shape = (len(batch), len(h))
        if method == "Laplace-RNM":
            alive = np.ones(shape, dtype=bool)
            for r in range(k):
                y = h + scale * rng.laplace(size=shape)
                y[~alive] = -np.inf
                batch[:, r] = y.argmax(axis=1)
                alive[rows, batch[:, r]] = False
        else:
            # A single noisy ordering has the peeling index distribution.
            y = h + scale * rng.gumbel(size=shape)
            top = np.argpartition(y, -k, axis=1)[:, -k:]
            order = np.argsort(-y[rows[:, None], top], axis=1)
            batch[:] = top[rows[:, None], order]
    return indices


def joint_location(h, indices, gamma):
    """Compute gamma * logsumexp(h[remaining] / gamma) at every peel.

    Updating a log-sum-exp tree preserves the summation order of Figure R1.
    Each row gets its own copy so that its selected indices can be removed.
    """
    width = 1 << (len(h) - 1).bit_length()
    tree = np.full(2 * width, -np.inf)
    tree[width : width + len(h)] = h / gamma
    depth = width.bit_length() - 1
    for level in reversed(range(depth)):
        nodes = np.arange(1 << level, 1 << (level + 1))
        tree[nodes] = np.logaddexp(tree[2 * nodes], tree[2 * nodes + 1])
    centers = np.empty(indices.shape)
    for start in range(0, len(indices), 100):
        batch = indices[start : start + 100]
        trees = np.tile(tree, (len(batch), 1))
        rows = np.arange(len(batch))
        for r, chosen in enumerate(batch.T):
            # Preserve the recorded subtraction and addition for exact replay.
            excess = gamma * trees[:, 1] - h[chosen]
            centers[start : start + len(batch), r] = h[chosen] + excess
            pos = width + chosen
            trees[rows, pos] = -np.inf
            for _ in range(depth):
                pos //= 2
                trees[rows, pos] = np.logaddexp(trees[rows, 2 * pos], trees[rows, 2 * pos + 1])
    return centers


def simulate(h, row, config, n):
    """Generate both outputs in order, then compute per-repetition metrics."""
    method, k = row["method"], config["k"]
    s, t = row["selection_scale"], row["release_scale"]
    indices = select(h, k, n, s, method, config["selection_seed"])
    rng = np.random.default_rng(config["release_seed"])
    if method == "JG-RNM":
        # Conditional simulation of the joint mechanism, using the maximum law.
        center = joint_location(h, indices, s)
        released = center + s * (rng.gumbel(size=(n, k)) - np.euler_gamma)
    elif method == "TG-RNM":
        released = h[indices] + t * (rng.gumbel(size=(n, k)) - np.euler_gamma)
    elif method == "Laplace-RNM":
        released = h[indices] + t * rng.laplace(size=(n, k))
    elif method == "GG-RNM":
        released = h[indices] + t * rng.normal(size=(n, k))
    else:
        raise ValueError(method)

    top = np.argsort(-h, kind="stable")[:k]
    prop = np.isin(indices, top).mean(axis=1)
    mse = np.mean((released - h[top]) ** 2, axis=1)
    return indices, released, prop, mse
