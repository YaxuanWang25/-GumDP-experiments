"""Fixed-seed peeling samplers for Figure 2."""

import numpy as np


def indices(h, k, n, scale, family, seed):
    if family not in ("gumbel", "laplace"):
        raise ValueError(family)
    rng = np.random.default_rng(seed)
    out = np.empty((n, k), np.int32)
    d = len(h)
    batch = max(4, min(100, 1000000 // d))
    for s in range(0, n, batch):
        m = min(batch, n - s)
        rr = np.arange(m)
        if family == "gumbel":
            y = h[None, :] + scale * rng.gumbel(size=(m, d))
            ii = np.argpartition(y, -k, axis=1)[:, -k:]
            out[s : s + m] = ii[rr[:, None], np.argsort(-y[rr[:, None], ii], axis=1)]
        else:
            alive = np.ones((m, d), bool)
            for r in range(k):
                z = rng.laplace(size=(m, d))
                y = h[None, :] + scale * z
                y[~alive] = -np.inf
                ii = y.argmax(axis=1)
                out[s : s + m, r] = ii
                alive[rr, ii] = False
    return out


def _rnm_indices(h, k, n, scale, family, seed):
    if family != "laplace":
        raise ValueError(family)
    head = min(len(h), max(96, k + 16))
    if head == len(h):
        return indices(h, k, n, scale, family, seed)
    order = np.argsort(-h, kind="stable")
    values = h[order]
    tail_count = len(h) - head
    out = np.empty((n, k), np.int32)
    rng = np.random.default_rng(seed)
    noise = rng.laplace
    rows = np.arange(n)
    for r in range(k):
        y = values[:head] + scale * noise(size=(n, head))
        for j in range(r):
            pos = out[:, j]
            valid = pos < head
            y[rows[valid], pos[valid]] = -np.inf
        best = np.argmax(y, axis=1)
        threshold = y[rows, best]
        # Every tail item has raw score <= values[head]. Generate precisely
        # the subset with noise above (threshold-values[head])/scale. A
        # uniform tail probability in [0, pmax] samples that truncated noise.
        t = (threshold - values[head]) / scale
        pmax = 0.5 * np.exp(-np.abs(t))
        pmax[t < 0] = 1 - pmax[t < 0]
        counts = rng.binomial(tail_count, pmax)
        for i in np.flatnonzero(counts):
            count = counts[i]
            if count > tail_count // 10:
                # Use independent *conditional* samples here as well. The
                # binomial count is already known and cannot be discarded.
                pos = np.sort(rng.choice(tail_count, count, replace=False)) + head
            else:
                pos = rng.choice(tail_count, count, replace=False) + head
            u = np.maximum(rng.random(count) * pmax[i], np.nextafter(0.0, 1.0))
            z = np.empty(count)
            left = u <= 0.5
            z[left] = -np.log(2 * u[left])
            z[~left] = np.log(2 * (1 - u[~left]))
            candidate = values[pos] + scale * z
            if r:
                candidate[np.isin(pos, out[i, :r])] = -np.inf
            j = np.argmax(candidate)
            if candidate[j] > threshold[i]:
                best[i] = pos[j]
        out[:, r] = best
    return order[out]


def excesses(h, ids, scale, order):
    """Compute the per-history log-sum-exp excess from each sampled order.

    The active set consists of the future selected indices plus a fixed
    complement for this trajectory. Find the highest-scoring index in that
    complement. In its units each remaining weight is at most one and its own
    weight is one, so that removing at most k lower weights is stable.
    """
    n, k = ids.shape
    if k == len(h):
        log_outside = np.full(n, -np.inf)
    else:
        ranks = np.empty(len(h), dtype=np.intp)
        ranks[order] = np.arange(len(h))
        picked = ranks[ids]
        present = np.ones((n, k + 2), dtype=bool)
        present[np.arange(n)[:, None], np.minimum(picked, k + 1)] = False
        first = np.argmax(present[:, : k + 1], axis=1)
        hs = h[order] / scale
        suffix = np.logaddexp.accumulate(hs[::-1])[::-1]
        ref = hs[first]
        base = np.exp(suffix[first] - ref)
        gaps = hs[picked] - ref[:, None]
        removed = np.sum(np.exp(np.minimum(gaps, 0.0)) * (picked > first[:, None]), axis=1)
        outside = base - removed
        assert np.all(outside > 0.999999)
        log_outside = ref + np.log(outside)
    forward = h[ids] / scale
    remaining = np.logaddexp.accumulate(np.column_stack((log_outside, forward[:, ::-1])), axis=1)[
        :, 1:
    ][:, ::-1]
    return np.maximum(0.0, scale * (remaining - forward))
