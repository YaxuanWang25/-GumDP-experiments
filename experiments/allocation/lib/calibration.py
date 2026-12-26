"""Privacy accounting for the seven stage allocations in Table R3."""

import math

import numpy as np
import privacy
from scipy import optimize, special


def tg_split(eps, mu_sel, mu_rel, k):
    """Find a feasible proof split for fixed selection and release scales."""

    def objective(es):
        return np.logaddexp(
            privacy.em_log_profile(es, mu_sel, k),
            privacy.gumbel_log_profile(eps - es, mu_rel, k),
        )

    # Include the kink where selection reaches its pure composition bound.
    grid = set(np.linspace(0, eps, 9))
    if k * mu_sel < eps:
        grid.add(k * mu_sel)
    grid = sorted(grid)
    values = [objective(es) for es in grid]
    candidates = list(zip(values, grid))
    for j, value in enumerate(values):
        if j > 0 and value > values[j - 1]:
            continue
        if j < len(grid) - 1 and value > values[j + 1]:
            continue
        bounds = (grid[max(0, j - 1)], grid[min(len(grid) - 1, j + 1)])
        result = optimize.minimize_scalar(
            objective, bounds=bounds, method="bounded", options={"xatol": 1e-10}
        )
        candidates.append((result.fun, result.x))
    log_delta, eps_sel = min(candidates)
    return math.exp(log_delta), float(eps_sel)


def tg_scales(eps, delta, k, dh, ratio):
    """Fix the scale ratio, then invert the joint upper bound in Theorem A.3."""
    if ratio == 1:
        # Equal scales use the same guards and solver as Appendix A.3.
        target = delta * (1 - 1e-5) * (1 - privacy.DELTA_MARGIN)
        mu = privacy._largest_mu(lambda x: privacy.tg_budget_split(eps, x, k)["log_delta"], target)
        s = dh / mu
        split = privacy.tg_budget_split(eps, dh / s, k)
        bound = split["delta_sel"] + split["delta_score"]
        bound = max(bound, tg_split(eps, dh / s, dh / s, k)[0])
        return s, s, bound

    def bound(scale):
        return tg_split(eps, dh / scale, dh / (ratio * scale), k)[0]

    # Report the feasible endpoint, with the numerical margin of Figure R1.
    target = delta * (1 - 2e-5)
    low, high = 0.0, 0.05
    for _ in range(70):
        if bound(high) <= target:
            break
        high *= 2
    else:
        raise ArithmeticError("Failed to bracket the TG-RNM scale")
    for _ in range(60):
        midpoint = (low + high) / 2
        if bound(midpoint) <= target:
            high = midpoint
        else:
            low = midpoint
        if high - low < high * 2e-5:
            break
    return high, ratio * high, bound(high)


def calibrate(method, rho, config):
    """Recompute both scales from public parameters and the allocation rule."""
    eps, delta, k = config["epsilon"], config["delta"], config["k"]
    dh = config["Delta_h"]
    target = delta * (1 - 1e-5)
    if method == "JG-RNM":
        mu = privacy._largest_mu(lambda x: privacy.gumbel_log_profile(eps, x, k), target)
        s = t = dh / mu
        bound = privacy.gumbel_profile(eps, dh / s, k)
    elif method == "TG-RNM":
        s, t, bound = tg_scales(eps, delta, k, dh, rho / (1 - rho))
    elif method == "Laplace-RNM":
        # Preserve total per-round privacy cost 2 * Delta_h / b*.
        b = dh * math.sqrt(10 * k * math.log(1 / target)) / eps
        s, t = b / (2 * rho), b / (2 * (1 - rho))
        cost = dh / s + dh / t
        advanced = math.sqrt(2 * k * math.log(1 / target)) * cost + k * cost * math.expm1(cost)
        if min(k * cost, advanced) > eps:
            raise ArithmeticError("Laplace composition exceeds the budget")
        bound = target
    elif method == "GG-RNM":
        # mu is the total GDP parameter. Each round gets mu / sqrt(k).
        mu = privacy._largest_mu(lambda x: privacy.gaussian_log_profile(eps, x), target)
        z = mu * math.sqrt(rho / k) / 2
        s = 2 * dh / (special.log_ndtr(z) - special.log_ndtr(-z))
        t = math.sqrt(k * dh**2 / ((1 - rho) * mu**2))
        bound = privacy.gaussian_profile(eps, mu)
    else:
        raise ValueError(method)
    if not 0 <= bound <= delta:
        raise ArithmeticError(f"Privacy target exceeded for {method}, rho={rho}")
    return dict(
        method=method,
        epsilon=eps,
        delta=delta,
        k=k,
        rho=rho,
        selection_scale=s,
        release_scale=t,
        certified_delta_upper=bound,
    )
