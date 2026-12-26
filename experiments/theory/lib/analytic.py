"""Closed-form trade-offs in Figures 1 and 2, from Sections 3.1--3.2."""

import numpy as np
from scipy.stats import chi2


def directional(alpha, mu, reverse=False):
    alpha = np.asarray(alpha, dtype=float)
    if reverse:
        return 1 - np.power(alpha, np.exp(-mu))
    return np.power(1 - alpha, np.exp(mu))


def gum_dp(alpha, mu):
    alpha = np.asarray(alpha, dtype=float)
    a1 = np.exp(mu / np.expm1(-mu))
    a2 = -np.expm1(mu * np.exp(-mu) / np.expm1(-mu))
    return np.where(
        alpha < a1,
        directional(alpha, mu, True),
        np.where(alpha < a2, a1 + a2 - alpha, directional(alpha, mu)),
    )


def gum_dp_composition(alpha, k, mu):
    alpha = np.asarray(alpha, dtype=float)
    threshold = 2 * k * mu / (-np.expm1(-mu))
    a1 = chi2.sf(threshold, 2 * k)
    a2 = chi2.cdf(threshold * np.exp(-mu), 2 * k)
    left = chi2.cdf(chi2.isf(alpha, 2 * k) * np.exp(-mu), 2 * k)
    right = chi2.sf(chi2.ppf(alpha, 2 * k) * np.exp(mu), 2 * k)
    return np.where(alpha < a1, left, np.where(alpha < a2, a1 + a2 - alpha, right))


def analytic_rows(figure, params):
    """Return numerical coordinates for each displayed curve on its alpha grid."""
    step = params["alpha_step"]
    alpha = np.arange(round(params["alpha_max"] / step) + 1) / (1 / step)
    mu = params["mu"]
    if figure == "figure_1a":
        values = [directional(alpha, mu, True), directional(alpha, mu), gum_dp(alpha, mu)]
    elif figure == "figure_1b":
        values = [gum_dp(alpha, m) for m in mu] + [1 - alpha]
    elif figure == "figure_2":
        values = [gum_dp_composition(alpha, params["k"], m) for m in mu] + [1 - alpha]
    else:
        raise ValueError(figure)
    return [
        dict(curve=i, alpha=float(x), beta=float(y))
        for i, ys in enumerate(values)
        for x, y in zip(alpha, ys)
    ]
