"""Calibration and re-evaluation of the four reported privacy bounds.

Only public parameters enter calibration. Numerical checks are not formal
interval-arithmetic certificates or proofs of globally minimal noise.
"""

import math

import numpy as np
import privacy
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def verify(row):
    sensitivity = float(row["sensitivity"])
    eps, k, delta, method = row["epsilon"], row["k"], row["delta"], row["method"]
    s, r = row["selection_scale"], row["release_scale"]
    target = delta * (1 - 1e-5)
    result = {}
    if method == "JG":
        bound = privacy.gumbel_profile(eps, sensitivity / s, k)
        result["mu"] = sensitivity / s
    elif method == "TG":
        assert s == r
        mu = sensitivity / s
        original_split = privacy.tg_budget_split(eps, mu, k)
        # Evaluate a fine proof-split grid including the pure-composition kink,
        # then refine every local minimum. This never changes the noise scale.
        endpoint = eps * 1e-12
        grid = list(np.linspace(endpoint, eps - endpoint, 1001))
        if endpoint < k * mu < eps - endpoint:
            grid.extend([k * mu, np.nextafter(k * mu, math.inf)])
        grid = sorted(set(float(e) for e in grid))

        def objective(e):
            return privacy.em_profile(float(e), mu, k) + privacy.gumbel_profile(
                eps - float(e), mu, k
            )

        vals = [objective(e) for e in grid]
        candidates = list(zip(vals, grid))
        candidates.append(
            (
                original_split["delta_sel"] + original_split["delta_score"],
                original_split["epsilon_sel"],
            )
        )
        for i in range(len(grid)):
            if (i == 0 or vals[i] <= vals[i - 1]) and (
                i == len(grid) - 1 or vals[i] <= vals[i + 1]
            ):
                lower, upper = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
                if upper > lower:
                    opt = minimize_scalar(
                        objective,
                        bounds=(lower, upper),
                        method="bounded",
                        options={"xatol": eps * 1e-13},
                    )
                    candidates.append((objective(float(opt.x)), float(opt.x)))
        bound, e0 = min(candidates)
        result.update(
            epsilon_sel=e0,
            epsilon_score=eps - e0,
            delta_sel=privacy.em_profile(e0, mu, k),
            delta_score=privacy.gumbel_profile(eps - e0, mu, k),
            original_split=original_split,
            split_search="1001-node grid plus pure-composition kink; each located minimum refined; original feasible split included",
            dense_grid_best_bound=min(vals),
            noise_scale_changed_by_verification=False,
        )
    elif method == "Laplace":
        assert s == r
        native = eps <= 0.5 and delta <= 0.1 and k >= 10
        if native:
            expected = sensitivity * math.sqrt(10 * k * math.log(1 / target)) / eps
            np.testing.assert_allclose(s, expected, rtol=2e-14, atol=1e-14)
            assert row["accountant"] == "Dwork2021_Theorem3_native_range"
            bound = target
            result.update(
                native_theorem_range=True,
                expected_native_scale=expected,
                selected_branch="native",
                accountant_changed=False,
                scope="Original native theorem formula retained; not necessarily smallest noise over alternative bounds.",
            )
        else:
            raise ValueError(
                "This package only contains the displayed native-range Laplace settings."
            )
    elif method == "GG":
        mu = math.sqrt(2 * k) * sensitivity / r
        t = mu / 2 * math.sqrt(0.5 / k)
        expected_selection = 2 * sensitivity / (log_ndtr(t) - log_ndtr(-t))
        np.testing.assert_allclose(s, expected_selection, rtol=2e-13, atol=1e-15)
        bound = privacy.gaussian_profile(eps, mu)
        result.update(
            gdp_mu=mu,
            selection_gdp_squared_share=0.5,
            accounting_scope="Default GG GDP calibration for the complete output",
        )

    else:
        raise ValueError(method)
    assert bound <= target, (method, delta, bound, target)
    result.update(
        verified_delta_upper=bound,
        calibration_target=target,
        passes_target=True,
        passes_nominal_budget=True,
    )
    return result


def calibrate(cfg, method):
    """Calibrate the two noise scales using the public parameters in Appendix A.3."""
    eps, delta, k = float(cfg["epsilon"]), float(cfg["delta"]), int(cfg["k"])
    B = int(cfg["B"])
    d = 108875
    target = delta * (1 - 1e-5)
    if method == "JG":
        mu = privacy._largest_mu(lambda x: privacy.gumbel_log_profile(eps, x, k), target)
        s = r = 1 / mu
        bound = privacy.gumbel_profile(eps, 1 / s, k)
        accountant = "Theorem4_k_GumDP"
    elif method == "TG":
        # Apply the TG 1e-6 inner margin after the shared 1e-5 outer margin.
        mu = privacy._largest_mu(
            lambda x: privacy.tg_budget_split(eps, x, k)["log_delta"],
            target * (1 - privacy.DELTA_MARGIN),
        )
        s = r = 1 / mu
        split = privacy.tg_budget_split(eps, 1 / s, k)
        bound = split["delta_sel"] + split["delta_score"]
        accountant = "TheoremA3_EM_moment_plus_GumDP_optimized_proof_split"
    elif method == "Laplace":
        if not (eps <= 0.5 and delta <= 0.1 and k >= 10):
            raise ValueError("The displayed real-data grid lies in the native theorem range.")
        s = r = math.sqrt(10 * k * math.log(1 / target)) / eps
        bound = target
        accountant = "Dwork2021_Theorem3_native_range"
    elif method == "GG":
        mu = privacy._largest_mu(lambda x: privacy.gaussian_log_profile(eps, x), target)
        t = mu * math.sqrt(0.5 / k) / 2
        s = 2 / (log_ndtr(t) - log_ndtr(-t))
        r = math.sqrt(2 * k) / mu
        bound = privacy.gaussian_profile(eps, mu)
        accountant = "KuangGangXia2026_native_GDP"

    else:
        raise ValueError(method)
    row = dict(
        epsilon=eps,
        delta=delta,
        k=k,
        B=B,
        d=d,
        sensitivity=float(B),
        method=method,
        selection_scale=s * B,
        release_scale=r * B,
        unit_selection_scale=s,
        unit_release_scale=r,
        certified_delta_upper=bound,
        accountant=accountant,
        calibration_action="calibrated",
    )
    check = verify(row)
    row["verified_delta_upper"] = check["verified_delta_upper"]
    return row, clean(check)
