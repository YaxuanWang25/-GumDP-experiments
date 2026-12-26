"""Deterministic basic/advanced versus directional Gumbel composition.

The same-scale mechanisms have common monotonicity; two valid analyses are
compared, not two datasets or Monte Carlo outcomes.
"""

import math
from decimal import Decimal, localcontext

import numpy as np


def logsumexp(values):
    largest = np.max(values)
    return largest + np.log(np.sum(np.exp(values - largest)))


def bisect_root(function, left, right, tolerance=2e-13):
    """Bracketed monotone root inversion."""
    fleft = function(left)
    assert fleft * function(right) <= 0
    for _ in range(180):
        middle = (left + right) / 2
        fmiddle = function(middle)
        if fmiddle == 0 or right - left <= tolerance:
            return middle
        if fleft * fmiddle <= 0:
            right = middle
        else:
            left, fleft = middle, fmiddle
    raise RuntimeError("Root bisection did not converge")


def golden_minimum(function, left, right, tolerance=1e-12):
    """Refine a local minimum bracket detected by the dense initial grid."""
    ratio = (math.sqrt(5) - 1) / 2
    x, y = right - ratio * (right - left), left + ratio * (right - left)
    fx, fy = function(x), function(y)
    for _ in range(180):
        if right - left <= tolerance:
            break
        if fx <= fy:
            right, y, fy = y, x, fx
            x = right - ratio * (right - left)
            fx = function(x)
        else:
            left, x, fx = x, y, fy
            y = left + ratio * (right - left)
            fy = function(y)
    return min(fx, fy)


def log_single_delta(epsilon, mu):
    return np.log(np.expm1(mu)) + epsilon - (mu + epsilon) / (-np.expm1(-mu))


def log_gum_delta(epsilon, k, mu):
    """Corollary 2 profile using log Erlang survival and stable subtraction."""
    a = k * mu + epsilon
    x1 = a / np.expm1(mu)
    x0 = x1 + a
    j = np.arange(k)
    logfact = np.array([math.lgamma(int(v) + 1) for v in j])
    log_sf1 = logsumexp(j * np.log(x1) - logfact) - x1
    log_sf0 = logsumexp(j * np.log(x0) - logfact) - x0
    return log_sf1 + np.log(-np.expm1(epsilon + log_sf0 - log_sf1))


def high_precision_profile(epsilon, k, mu):
    """Independent 80-digit Decimal evaluation of the Corollary 2 profile."""
    with localcontext() as context:
        context.prec = 80
        epsilon, mu = Decimal(str(epsilon)), Decimal(str(mu))
        a = k * mu + epsilon
        x1 = a / (mu.exp() - 1)
        x0 = x1 + a

        def survival(x):
            term = Decimal(1)
            total = term
            for j in range(1, k):
                term *= x / j
                total += term
            return (-x).exp() * total

        return float(survival(x1) - epsilon.exp() * survival(x0))


def generic_log_bounds(epsilon, k, mu):
    """Return the combined, basic and optimized advanced log-delta bounds.

    For per-round epsilon u, the minimum feasible advanced slack equals
    exp(-(epsilon-k*u*expm1(u))**2/(2*k*u*u)). The drift must be < epsilon.
    We minimize over log(u), then take min(1, basic, advanced).
    """
    upper = bisect_root(lambda u: k * u * np.expm1(u) - epsilon, 1e-14, 10.0)

    def objective(log_u):
        u = np.exp(log_u)
        drift = k * u * np.expm1(u)
        log_zeta = -((epsilon - drift) ** 2) / (2 * k * u * u)
        return np.logaddexp(np.log(k) + log_single_delta(u, mu), log_zeta)

    grid = np.linspace(np.log(upper) - 28, np.log(upper), 600)
    values = objective(grid)
    candidates = [float(values.min())]
    for i in range(1, len(grid) - 1):
        if values[i] <= values[i - 1] and values[i] <= values[i + 1]:
            candidates.append(float(golden_minimum(objective, grid[i - 1], grid[i + 1])))
    advanced = min(candidates)
    basic = np.log(k) + log_single_delta(epsilon / k, mu)
    return min(0.0, basic, advanced), basic, advanced


def epsilon_for_profile(log_profile, delta):
    target = np.log(delta)
    if log_profile(1e-12) <= target:
        return 0.0
    right = 1.0
    while log_profile(right) > target:
        right *= 2
        if right > 1e5:
            raise RuntimeError("Privacy-budget root could not be bracketed")
    return bisect_root(lambda e: log_profile(e) - target, 1e-12, right)


def budgets(k, mu=0.05, delta=1e-5):
    gum = epsilon_for_profile(lambda e: log_gum_delta(e, k, mu), delta)
    basic = epsilon_for_profile(lambda e: generic_log_bounds(e, k, mu)[1], delta)
    advanced = epsilon_for_profile(lambda e: generic_log_bounds(e, k, mu)[2], delta)
    generic = min(basic, advanced)
    profile_check = float(np.exp(generic_log_bounds(generic, k, mu)[0]))
    decimal_check = high_precision_profile(gum, k, mu)
    assert np.isclose(decimal_check, delta, rtol=1e-9, atol=1e-15)
    assert np.isclose(profile_check, delta, rtol=1e-9, atol=1e-15)
    assert gum <= generic + 1e-10
    return {
        "k": int(k),
        "mu": float(mu),
        "delta": float(delta),
        "epsilon_corollary2": float(gum),
        "epsilon_generic": float(generic),
        "epsilon_basic": float(basic),
        "epsilon_advanced": float(advanced),
        "generic_branch": "basic" if basic <= advanced else "advanced",
        "corollary2_delta_decimal": decimal_check,
        "generic_delta_check": profile_check,
    }
