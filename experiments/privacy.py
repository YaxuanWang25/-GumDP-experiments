"""Gumbel and exponential-mechanism privacy profiles used in the displayed experiments.

The four utility benchmarks use Assumption 2. The theory module also uses
these functions with the directional bounds specified in Appendix A.1.
Calibration depends only on public parameters. It gives sufficient noise scales.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy import optimize, special

DELTA_MARGIN = 1e-6
MU_RTOL = 1e-8
_LOG_ROUND_GUARD = 2e-12
_LD = np.longdouble


def _logdiffexp(a: float, b: float) -> float:
    """log(exp(a)-exp(b)), without subtracting nearly equal probabilities."""
    if a == -math.inf:
        return -math.inf
    if b == -math.inf:
        return a
    if b > a:
        if b - a < 5e-11 * max(1.0, abs(a), abs(b)):
            # Return a positive roundoff allowance, never an optimistic zero.
            allowance = max(32 * np.finfo(float).eps * max(1.0, abs(a), abs(b)), 2 * (b - a))
            return a + math.log(allowance)
        raise ArithmeticError(f"Negative probability difference: {a=}, {b=}")
    if a == b:
        allowance = 32 * np.finfo(float).eps * max(1.0, abs(a))
        return a + math.log(allowance)
    return a + math.log(-math.expm1(b - a))


@lru_cache(maxsize=64)
def _factorials(k: int) -> tuple[np.ndarray, np.ndarray]:
    j = np.arange(k, dtype=float)
    return j, special.gammaln(j + 1.0)


def _gamma_logsf_integer(k: int, x: float) -> float:
    """Gamma(k,1) log SF; exact finite-sum formula for integer k.

    gammaincc handles the central region accurately; the finite sum avoids
    underflow in the far tail.  This equals chi2.logsf(2*x, 2*k).
    """
    if x <= 0:
        return 0.0
    sf = float(special.gammaincc(k, x))
    if sf > 0:
        return math.log(sf)
    j, logfact = _factorials(k)
    return float(special.logsumexp(j * math.log(x) - logfact) - x)


def gumbel_log_profile(eps: float, mu: float, k: int = 1) -> float:
    """Log Corollary-2 delta_k(eps,mu), including a tiny roundoff guard."""
    if eps < 0 or mu < 0 or int(k) != k or k < 1:
        raise ValueError("eps and mu must be nonnegative; k is a positive integer")
    if mu == 0:
        return -math.inf
    a = k * mu + eps
    # x0 - x1 = a exactly algebraically; expm1 is important at small mu.
    if mu > 700:
        x1 = 0.0
    else:
        x1 = a / math.expm1(mu)
    x0 = x1 + a
    log_first = _gamma_logsf_integer(int(k), x1)
    log_second = eps + _gamma_logsf_integer(int(k), x0)
    answer = _logdiffexp(log_first, log_second)
    return min(0.0, answer + _LOG_ROUND_GUARD)


def gumbel_profile(eps: float, mu: float, k: int = 1) -> float:
    """The manuscript's k-fold same-sign Gumbel privacy profile."""
    return math.exp(gumbel_log_profile(eps, mu, k))


def gaussian_log_profile(eps: float, mu: float) -> float:
    """Log GDP profile Phi(mu/2-eps/mu)-exp(eps)Phi(-mu/2-eps/mu)."""
    if eps < 0 or mu < 0:
        raise ValueError("eps and mu must be nonnegative")
    if mu == 0:
        return -math.inf
    first = float(special.log_ndtr(mu / 2.0 - eps / mu))
    second = eps + float(special.log_ndtr(-mu / 2.0 - eps / mu))
    return min(0.0, _logdiffexp(first, second) + _LOG_ROUND_GUARD)


def gaussian_profile(eps: float, mu: float) -> float:
    return math.exp(gaussian_log_profile(eps, mu))


def _log_exprel_neg(x: np.longdouble) -> np.longdouble:
    """log((1-exp(-x))/x), stably evaluated near zero."""
    if x == 0:
        return _LD(0)
    if x < _LD("0.001"):
        # -x/2 + x^2/24 - x^4/2880 + x^6/181440 + O(x^8).
        x2 = x * x
        return -x / 2 + x2 / 24 - x2 * x2 / 2880 + x2**3 / 181440
    return np.log(-np.expm1(-x) / x)


def _em_stationary(v: np.longdouble, ml: np.longdouble):
    lvm = _log_exprel_neg(v + ml)
    if v > 40:
        # Difference of log(v+mu) and log(v) would lose u at very large t.
        u = np.log1p(ml / v) + np.log(-np.expm1(-v)) - np.log(-np.expm1(-(v + ml)))
    else:
        u = _log_exprel_neg(v) - lvm
    return min(ml, max(_LD(0), u)), lvm


def em_log_mgf(t: float, mu: float, *, return_u: bool = False):
    """Exact analytic inner supremum H(t;mu) in the bounded-range composition bound.

    For t>0 the objective is concave in u.  Its unique stationary point is
    exp(-u*) = t/(t+1) * (1-exp(-(t+1)mu))/(1-exp(-t mu)).
    Computing u*=L(t mu)-L((t+1)mu) avoids small-mu cancellation.
    Endpoints have value zero and are included explicitly.
    """
    if t < 0 or mu < 0:
        raise ValueError("t and mu must be nonnegative")
    if t == 0 or mu == 0:
        return (0.0, 0.0) if return_u else 0.0
    ml, tl = _LD(mu), _LD(t)
    v = tl * ml
    u, lvm = _em_stationary(v, ml)
    # At the stationary point, the bracketed probability equals
    # (1-exp(-(t+1)mu))/((1-exp(-mu))*(t+1)).
    value = v - tl * u + lvm - _log_exprel_neg(ml)
    value = float(max(_LD(0), value))
    return (value, float(u)) if return_u else value


@lru_cache(maxsize=250_000)
def em_log_profile(eps: float, mu: float, k: int = 1) -> float:
    """Certified Chernoff upper bound from the bounded-range moment bound plus pure composition.

    Inner supremum is analytic.  The outer one-dimensional minimization is
    convex in t; every evaluated t is itself a valid upper bound.  Numerical
    optimization can therefore be conservative but cannot become optimistic
    merely by missing the outer minimizer.
    """
    eps, mu, k = float(eps), float(mu), int(k)
    if eps < 0 or mu < 0 or k < 1:
        raise ValueError("invalid EM profile parameters")
    if mu == 0 or eps >= k * mu:
        return -math.inf
    if eps == 0:
        return 0.0

    def objective(v: float) -> float:
        if v == 0:
            return 0.0
        # Algebraically cancel the leading t terms before floating-point
        # evaluation, especially when eps is very close to the pure-DP bound.
        vl, ml = _LD(v), _LD(mu)
        u, lvm = _em_stationary(vl, ml)
        return float(
            vl * ((_LD(k) * ml - _LD(eps)) / ml)
            - _LD(k) * (vl / ml) * u
            + _LD(k) * (lvm - _log_exprel_neg(ml))
        )

    ratio = eps / (k * mu)
    upper = max(1.0, min(1e6, 2.0 / max(1e-12, 1.0 - ratio)))
    fu, fh = objective(upper), objective(upper / 2.0)
    for _ in range(80):
        if fu > fh:
            break
        upper *= 2.0
        fh, fu = fu, objective(upper)
    else:
        raise ArithmeticError("Could not bracket convex EM Chernoff minimum")
    result = optimize.minimize_scalar(
        objective,
        bounds=(0.0, upper),
        method="bounded",
        options={"xatol": 1e-10, "maxiter": 150},
    )
    candidates = [0.0, objective(float(result.x)), fu, fh]
    # Adding a log-scale guard is conservative at the evaluated candidates.
    return min(0.0, min(candidates) + k * _LOG_ROUND_GUARD)


def em_profile(eps: float, mu: float, k: int = 1) -> float:
    return math.exp(em_log_profile(eps, mu, k))


def _largest_mu(log_profile: Callable[[float], float], target: float) -> float:
    """Conservative feasible endpoint of a monotone scalar inversion."""
    logtarget = math.log(target)
    lo, hi = 0.0, 1.0
    while log_profile(hi) <= logtarget:
        lo, hi = hi, 2.0 * hi
        if hi > 1e8:
            raise ArithmeticError("Privacy scale root could not be bracketed")
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if log_profile(mid) <= logtarget:
            lo = mid
        else:
            hi = mid
        if lo > 0 and hi - lo <= MU_RTOL * lo:
            break
    if lo <= 0:
        raise ArithmeticError("No positive feasible privacy parameter found")
    return lo


def tg_budget_split(eps: float, mu: float, k: int) -> dict:
    """Search a proof epsilon split; each returned split is a valid bound.

    Endpoints, the pure-composition kink, a coarse locating grid, and bounded
    refinements are compared.  No unproved global optimality claim is made.
    """
    endpoint = max(1e-14, eps * 1e-12)
    lower, upper = endpoint, eps - endpoint

    def value(e: float) -> float:
        return float(
            np.logaddexp(
                em_log_profile(float(e), mu, k),
                gumbel_log_profile(eps - float(e), mu, k),
            )
        )

    grid = list(np.linspace(lower, upper, 9))
    if lower < k * mu < upper:
        grid.extend([k * mu, np.nextafter(k * mu, math.inf)])
    grid = sorted(set(float(e) for e in grid))
    values = [value(e) for e in grid]
    candidates = list(zip(values, grid))
    # Refine every located local minimum, including neighborhoods of a boundary.
    for j in range(len(grid)):
        if (j == 0 or values[j] <= values[j - 1]) and (
            j == len(grid) - 1 or values[j] <= values[j + 1]
        ):
            left, right = grid[max(0, j - 1)], grid[min(len(grid) - 1, j + 1)]
            if right > left:
                result = optimize.minimize_scalar(
                    value,
                    bounds=(left, right),
                    method="bounded",
                    options={"xatol": max(1e-13, eps * 1e-10), "maxiter": 120},
                )
                candidates.append((value(float(result.x)), float(result.x)))
    logdelta, e = min(candidates)
    return {
        "log_delta": float(logdelta),
        "epsilon_sel": float(e),
        "epsilon_score": float(eps - e),
        "delta_sel": em_profile(e, mu, k),
        "delta_score": gumbel_profile(eps - e, mu, k),
    }
