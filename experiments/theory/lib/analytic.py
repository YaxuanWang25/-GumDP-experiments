"""The two directional trade-offs and their envelope in Figure 1."""

import numpy as np
from scipy.stats import chi2


def directional(alpha, mu, reverse=False):
    alpha = np.asarray(alpha, dtype=float)
    if reverse:
        return 1 - np.power(alpha, np.exp(-mu))
    return np.power(1 - alpha, np.exp(mu))


def contacts(mu):
    """The endpoints of the linear segment of the trade-off curve."""
    a1 = np.exp(mu / np.expm1(-mu))
    a2 = -np.expm1(mu * np.exp(-mu) / np.expm1(-mu))
    return a1, a2


def gum_dp(alpha, mu):
    alpha = np.asarray(alpha, dtype=float)
    a1, a2 = contacts(mu)
    return np.where(
        alpha < a1,
        directional(alpha, mu, True),
        np.where(alpha < a2, a1 + a2 - alpha, directional(alpha, mu)),
    )


def gum_dp_composition(alpha, k, mu):
    """Independent chi-square formula used at k = 1 to verify Figure 1."""
    alpha = np.asarray(alpha, dtype=float)
    threshold = 2 * k * mu / (-np.expm1(-mu))
    a1 = chi2.sf(threshold, 2 * k)
    a2 = chi2.cdf(threshold * np.exp(-mu), 2 * k)
    left = chi2.cdf(chi2.isf(alpha, 2 * k) * np.exp(-mu), 2 * k)
    right = chi2.sf(chi2.ppf(alpha, 2 * k) * np.exp(mu), 2 * k)
    return np.where(alpha < a1, left, np.where(alpha < a2, a1 + a2 - alpha, right))


def analytic_rows(params):
    """Return numerical coordinates for each displayed curve on its alpha grid."""
    step = params["alpha_step"]
    alpha = np.arange(round(params["alpha_max"] / step) + 1) / (1 / step)
    mu = params["mu"]
    values = [directional(alpha, mu, True), directional(alpha, mu), gum_dp(alpha, mu)]
    return [
        dict(curve=i, alpha=float(x), beta=float(y))
        for i, ys in enumerate(values)
        for x, y in zip(alpha, ys)
    ]
