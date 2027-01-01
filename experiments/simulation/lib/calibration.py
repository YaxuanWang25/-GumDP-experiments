"""Displayed Fig. 2 calibrations using public parameters only.

The TG calculation chooses the proof budget split by minimizing the
privacy bound. Calibration uses only public parameters.
"""

import math

import numpy as np
import privacy
from scipy import special

MARGIN = 1e-5


def gg_reference_parameters(gamma, sigma, k, sensitivity):
    """Total GDP parameter and the corresponding literature selection scale."""
    mu = math.sqrt(2 * k) * sensitivity / sigma
    t = mu / (2 * math.sqrt(2 * k))
    expected_gamma = 2 * sensitivity / (special.log_ndtr(t) - special.log_ndtr(-t))
    return mu, float(expected_gamma)


def calibrate(row, config):
    eps, delta, k = float(row["epsilon"]), float(row["delta"]), int(row["k"])
    dh = config["Delta_h"]
    name = row["method"]
    target = delta * (1 - MARGIN)
    if name == "JG-RNM":
        mu = privacy._largest_mu(lambda x: privacy.gumbel_log_profile(eps, x, k), target)
        s = t = dh / mu
        bound = privacy.gumbel_profile(eps, dh / s, k)
        accountant = "Theorem4_k_GumDP"
    elif name == "TG-RNM":
        mu = privacy._largest_mu(
            lambda x: privacy.tg_budget_split(eps, x, k)["log_delta"],
            target * (1 - privacy.DELTA_MARGIN),
        )
        s = t = dh / mu
        z = privacy.tg_budget_split(eps, dh / s, k)
        bound = z["delta_sel"] + z["delta_score"]
        accountant = "TheoremA3_EM_moment_plus_GumDP_optimized_proof_split"
    elif name.startswith("Laplace"):
        # Every displayed setting is inside the original theorem's range.
        if not (eps <= 0.5 and delta <= 0.1 and k >= 10):
            raise ValueError("Outside the displayed native Laplace range")
        s = t = dh * math.sqrt(10 * k * math.log(1 / target)) / eps
        bound = target
        accountant = "Dwork2021_Theorem3_native_range"
    elif name.startswith("GG"):
        mu = privacy._largest_mu(lambda x: privacy.gaussian_log_profile(eps, x), target)
        z = mu * math.sqrt(0.5 / k) / 2
        s = 2 * dh / (special.log_ndtr(z) - special.log_ndtr(-z))
        t = math.sqrt(2 * k) * dh / mu
        bound = privacy.gaussian_profile(eps, mu)
        accountant = "KuangGangXia2026_equal_GDP_squared_allocation"
    else:
        raise ValueError(name)
    if bound > delta:
        raise ArithmeticError((name, bound, delta))
    out = dict(row)
    out.update(
        selection_scale=float(s),
        release_scale=float(t),
        certified_delta_upper=float(bound),
        accountant=accountant,
    )
    return out


def bound_at_saved_scale(row, config):
    eps, delta, k = float(row["epsilon"]), float(row["delta"]), int(row["k"])
    dh = config["Delta_h"]
    name = row["method"]
    s, t = row["selection_scale"], row["release_scale"]
    if name == "JG-RNM":
        return privacy.gumbel_profile(eps, dh / s, k)
    if name == "TG-RNM":
        split = privacy.tg_budget_split(eps, dh / s, k)
        return split["delta_sel"] + split["delta_score"]
    if name == "Laplace-RNM":
        required = dh * math.sqrt(10 * k * math.log(1 / (delta * (1 - MARGIN)))) / eps
        if s < required * (1 - 1e-12) or t != s:
            raise ArithmeticError("Native Laplace scales fail formula")
        return delta * (1 - MARGIN)
    if name == "GG-RNM":
        mu, expected = gg_reference_parameters(s, t, k, dh)
        np.testing.assert_allclose(s, expected, rtol=2e-12, atol=1e-14)
        return privacy.gaussian_profile(eps, mu)
    raise ValueError(name)
