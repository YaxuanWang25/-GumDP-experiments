"""Exact fresh-noise peeling grouped by identical non-private scores.

For m equal-score candidates, a group maximum has CDF F(x)^m.
Independent group maxima reproduce the full noisy maximum. Conditional on a
winning group, exchangeability makes its winning identity uniform among the
remaining identities, independently of the maximum. No score truncation or
conditional-expectation substitution is used.
"""

import numpy as np

METHODS = ("JG-RNM", "TG-RNM", "Laplace-RNM", "GG-RNM")


def simulate(
    h,
    k,
    n,
    method,
    selection_scale,
    release_scale,
    selection_seed,
    release_seed,
    identity_seed,
    batch=100,
):
    h = np.asarray(h, dtype=float)
    values, groups, counts = np.unique(h, return_inverse=True, return_counts=True)
    group_order = np.argsort(groups, kind="stable")
    members = np.split(group_order, np.cumsum(counts)[:-1])
    rng = np.random.default_rng(selection_seed)
    rng_rel = np.random.default_rng(release_seed)
    rng_id = np.random.default_rng(identity_seed)
    selected = np.empty((n, k), np.int32)
    released = np.empty((n, k))
    if method not in METHODS:
        raise ValueError(method)
    family = "laplace" if method == "Laplace-RNM" else "gumbel"
    for start in range(0, n, batch):
        m = min(batch, n - start)
        row = np.arange(m)
        alive = np.broadcast_to(counts, (m, len(counts))).copy()
        for r in range(k):
            log_u = np.log(rng.random(alive.shape))
            safe = np.maximum(alive, 1)
            if family == "gumbel":
                perturb = np.log(safe) - np.log(-log_u)
            else:
                survival = -np.expm1(log_u / safe)
                perturb = np.where(
                    survival < 0.5, -np.log(2 * survival), np.log(2) + np.log1p(-survival)
                )
            noisy = values[None, :] + selection_scale * perturb
            noisy[alive == 0] = -np.inf
            winner = noisy.argmax(axis=1)
            for b, g in enumerate(winner):
                ids = members[g]
                if len(ids) == 1:
                    selected[start + b, r] = ids[0]
                else:
                    while True:
                        choice = ids[rng_id.integers(len(ids))]
                        if choice not in selected[start + b, :r]:
                            break
                    selected[start + b, r] = choice
            alive[row, winner] -= 1
            if method == "JG-RNM":
                released[start : start + m, r] = (
                    noisy[row, winner] - np.euler_gamma * selection_scale
                )
            elif method == "TG-RNM":
                released[start : start + m, r] = values[winner] + release_scale * (
                    rng_rel.gumbel(size=m) - np.euler_gamma
                )
            elif method == "Laplace-RNM":
                released[start : start + m, r] = values[winner] + release_scale * rng_rel.laplace(
                    size=m
                )
            else:
                released[start : start + m, r] = values[winner] + release_scale * rng_rel.normal(
                    size=m
                )
    order = np.argsort(-h, kind="stable")
    true_top = h[order[:k]]
    prop = np.isin(selected, order[:k]).mean(axis=1)
    mse = ((released - true_top[None, :]) ** 2).mean(axis=1)
    assert np.all(np.diff(np.sort(selected, axis=1), axis=1) > 0)
    assert np.isfinite(released).all()
    return dict(indices=selected, released_scores=released, prop=prop, mse=mse, sse=k * mse)
