"""Theorem A.2 versus Theorem 4, using explicit feasible certificates.

Nested bounded scalar searches reproduce the evaluated bounds. A missed
minimum can only make the feasible bound conservative; no global optimality
of the numerical search is asserted.
"""

import math
from decimal import Decimal, localcontext

from privacy import em_log_mgf, gumbel_log_profile
from scipy.optimize import minimize_scalar


def scalar_u(mu, delta0):
    # Invert the manuscript's single-Gumbel profile, with u >= 0.
    C = math.log(math.expm1(mu)) - mu / (-math.expm1(-mu))
    return max(0.0, (C - math.log(delta0)) * math.expm1(mu))


def em_eps(br, k, delta_e):
    """Minimum evaluated epsilon for k selections with bounded range br."""
    if delta_e <= 0:
        return k * br
    L = -math.log(delta_e)

    # v = lambda*br. Every evaluated lambda gives a certified bound.
    def fun(lv):
        v = math.exp(lv)
        lam = v / br
        return (k * em_log_mgf(lam, br) + L) / lam

    res = minimize_scalar(fun, bounds=(-10, 12), method="bounded", options={"xatol": 1e-8})
    return min(k * br, float(res.fun))


def release_eps(mu, k, delta_g, kind):
    if kind == "basic":
        return k * scalar_u(mu, delta_g / k), 0.0

    def fun(p):
        eta = delta_g * p
        u = scalar_u(mu, delta_g * (1 - p) / k)
        return math.sqrt(2 * k * math.log(1 / eta)) * u + k * u * math.expm1(u)

    res = minimize_scalar(fun, bounds=(1e-7, 1 - 1e-7), method="bounded", options={"xatol": 1e-8})
    return float(res.fun), float(res.x)


def allocation_candidate(mu, k, delta=1e-5, detail=False):
    answers = []
    for kind in ["basic", "advanced"]:

        def fun(p):
            return em_eps(2 * mu, k, delta * p) + release_eps(mu, k, delta * (1 - p), kind)[0]

        res = minimize_scalar(
            fun, bounds=(1e-8, 1 - 1e-8), method="bounded", options={"xatol": 2e-7}
        )
        candidates = [(float(res.fun), float(res.x)), (fun(0.0), 0.0)]
        val, p = min(candidates)
        eg, q = release_eps(mu, k, delta * (1 - p), kind)
        ee = em_eps(2 * mu, k, delta * p)
        d0 = delta * (1 - p) * (1 - q) / k
        u = scalar_u(mu, d0)
        answers.append(
            {
                "epsilon_bound": val,
                "kind": kind,
                "delta_selection": delta * p,
                "delta_release": delta * (1 - p),
                "epsilon_selection": ee,
                "epsilon_release": eg,
                "per_round_epsilon": u,
                "per_round_delta": d0,
                "advanced_slack": delta * (1 - p) * q,
            }
        )
    ans = min(answers, key=lambda x: x["epsilon_bound"])
    return ans if detail else ans["epsilon_bound"]


def epsilon_using_assumption(mu, k, delta):
    """Conservative endpoint of log-profile inversion."""
    logtarget = math.log(delta)
    if gumbel_log_profile(0, mu, k) <= logtarget:
        return 0.0
    lo, hi = 0.0, 1.0
    while gumbel_log_profile(hi, mu, k) > logtarget:
        hi *= 2.0
    for _ in range(70):
        mid = (lo + hi) / 2
        if gumbel_log_profile(mid, mu, k) <= logtarget:
            hi = mid
        else:
            lo = mid
    return hi


def selection_certificate(br, k, delta, epsilon_reference):
    """Store one evaluated moment or use the pure k*br bound."""
    if epsilon_reference >= k * br - 1e-12:
        return dict(
            epsilon_selection=k * br,
            selection_method="pure",
            lambda_selection=None,
            log_mgf_selection=None,
            delta_selection_evaluated=0.0,
        )

    def fun(lv):
        lam = math.exp(lv) / br
        return (k * em_log_mgf(lam, br) - math.log(delta)) / lam

    result = minimize_scalar(fun, bounds=(-10, 12), method="bounded", options={"xatol": 1e-8})
    lam = math.exp(float(result.x)) / br
    h = em_log_mgf(lam, br)
    # Small positive allowance; evaluate the actual moment at this epsilon.
    epsilon = fun(float(result.x)) + 1e-11
    evaluated = math.exp(k * h - lam * epsilon)
    assert evaluated <= delta
    return dict(
        epsilon_selection=epsilon,
        selection_method="DDR20 MGF",
        lambda_selection=lam,
        log_mgf_selection=h,
        delta_selection_evaluated=evaluated,
    )


def eps_general(mu, k, delta, detail=False):
    """Use the allocation search, then rebuild and verify its certificate."""
    p = allocation_candidate(mu, k, delta, detail=True)
    original_epsilon = p["epsilon_bound"]
    p.update(selection_certificate(2 * mu, k, p["delta_selection"], p["epsilon_selection"]))
    # Avoid rounding down the analytically inverted scalar privacy profile.
    u = p["per_round_epsilon"] + 1e-12
    p["per_round_epsilon"] = u
    if p["kind"] == "basic":
        p["epsilon_release"] = k * u
    else:
        p["epsilon_release"] = math.sqrt(
            2 * k * math.log(1 / p["advanced_slack"])
        ) * u + k * u * math.expm1(u)
    p["epsilon_bound"] = math.nextafter(p["epsilon_selection"] + p["epsilon_release"], math.inf)
    p["per_round_delta_evaluated"] = math.exp(gumbel_log_profile(u, mu, 1))
    p["delta_total_allocated"] = (
        p["delta_selection"] + k * p["per_round_delta"] + p["advanced_slack"]
    )
    p["delta_total_evaluated"] = (
        p["delta_selection_evaluated"] + k * p["per_round_delta_evaluated"] + p["advanced_slack"]
    )
    p["delta_target"] = delta
    p["epsilon_search_value"] = original_epsilon
    assert p["per_round_delta_evaluated"] <= p["per_round_delta"]
    assert p["delta_total_allocated"] <= delta * (1 + 5e-15)
    assert p["delta_total_evaluated"] <= delta
    assert p["epsilon_bound"] >= original_epsilon - 1e-12
    return p if detail else p["epsilon_bound"]


def high_precision_profile(epsilon, mu, k):
    """Independent 80-digit finite-sum evaluation of both oriented losses."""
    with localcontext() as ctx:
        ctx.prec = 80
        m, e = Decimal(str(mu)), Decimal(str(epsilon))
        x1 = (k * m + e) / (m.exp() - 1)
        x0 = x1 + k * m + e

        def sf(x):
            return (-x).exp() * sum(x**j / Decimal(math.factorial(j)) for j in range(k))

        forward = sf(x1) - e.exp() * sf(x0)
        if e < k * m:
            y0 = (k * m - e) / (m.exp() - 1)
            y1 = m.exp() * y0
            reverse = (1 - sf(y1)) - e.exp() * (1 - sf(y0))
        else:
            reverse = Decimal(0)
        assert forward >= reverse - Decimal("1e-65")
        return float(forward), float(reverse)


def response_bound(mu, k, delta):
    """Q1.2b: compare separate and joint accounting under common monotonicity.

    With separate accounting, allocate p*delta to mu-bounded-range selection
    and (1-p)*delta to the k-fold GumDP score release. The endpoint p=0
    corresponds to pure DP for selection and is useful for k=1.
    """

    def objective(p):
        return em_eps(mu, k, delta * p) + epsilon_using_assumption(mu, k, delta * (1 - p))

    result = minimize_scalar(
        objective, bounds=(1e-10, 1 - 1e-10), method="bounded", options={"xatol": 1e-10}
    )
    if not result.success:
        raise ArithmeticError(result.message)
    p = min((0.0, float(result.x)), key=objective)
    selection = selection_certificate(mu, k, delta * p, em_eps(mu, k, delta * p))
    release = epsilon_using_assumption(mu, k, delta * (1 - p))
    total_delta = selection["delta_selection_evaluated"] + math.exp(
        gumbel_log_profile(release, mu, k)
    )
    if total_delta > delta * (1 + 1e-12):
        raise ArithmeticError("Q1.2b allocation exceeds the privacy budget")
    return {
        "k": k,
        "epsilon_separate": math.nextafter(selection["epsilon_selection"] + release, math.inf),
        "epsilon_joint": epsilon_using_assumption(mu, k, delta),
        "epsilon_selection": selection["epsilon_selection"],
        "epsilon_release": release,
        "delta_selection": delta * p,
        "delta_release": delta * (1 - p),
        "delta_evaluated": total_delta,
    }
