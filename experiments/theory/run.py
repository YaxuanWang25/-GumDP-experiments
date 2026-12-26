#!/usr/bin/env python3
"""Reproduce Figures 1, 2, B.1, B.2 and the privacy comparison in Q1.2b."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
PARAMS = json.loads((ROOT / "parameters.json").read_text())
MAIN = ("figure_1a", "figure_1b", "figure_2")


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="") as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows or not all(math.isfinite(v) for row in rows for v in row.values()):
        raise ValueError(f"Empty or nonfinite data in {path}")
    return rows


def response_rows():
    from lib.selection import response_bound

    p = PARAMS["appendix"]
    return [response_bound(p["mu"], k, p["delta"]) for k in PARAMS["response_q12b"]["k"]]


def compute(output):
    from lib.analytic import analytic_rows
    from lib.composition import budgets
    from lib.selection import eps_general, epsilon_using_assumption
    from privacy import gumbel_log_profile

    output.mkdir(parents=True, exist_ok=True)
    for name in MAIN:
        write_csv(output / f"{name}.csv", analytic_rows(name, PARAMS[name]))

    params = PARAMS["appendix"]
    mu, delta = params["mu"], params["delta"]
    if not math.isclose(mu, params["sensitivity"] / params["scale"]):
        raise ValueError("Expected mu = sensitivity / scale")
    write_csv(
        output / "figure_B1.csv",
        [budgets(k, mu, delta) for k in params["k"]],
        [
            "k",
            "mu",
            "delta",
            "epsilon_corollary2",
            "epsilon_generic",
            "epsilon_basic",
            "epsilon_advanced",
        ],
    )
    single = [
        dict(
            epsilon=e,
            delta_using_assumption=math.exp(gumbel_log_profile(e, mu)),
            delta_general=math.exp(gumbel_log_profile(e - 2 * mu, mu)),
        )
        for e in params["epsilon_single"]
    ]
    write_csv(output / "figure_B2a.csv", single)
    rows, certificates = [], []
    for k in params["k"]:
        certificate = eps_general(mu, k, delta, detail=True)
        rows.append(
            dict(
                k=k,
                epsilon_using_assumption=epsilon_using_assumption(mu, k, delta),
                epsilon_general=certificate["epsilon_bound"],
            )
        )
        certificates.append(dict(k=k, **certificate))
    write_csv(output / "figure_B2b.csv", rows)
    (output / "certificates.json").write_text(
        json.dumps(certificates, indent=2, allow_nan=False) + "\n"
    )
    write_csv(output / "response_q12b.csv", response_rows())


def check_curves(name, rows):
    """Check the grid, trade-off geometry and composition identities."""
    import numpy as np

    from lib.analytic import gum_dp_composition
    from lib.selection import high_precision_profile

    params = PARAMS[name]
    mus = np.atleast_1d(params["mu"])
    k = params.get("k", 1)
    count = 3 if name == "figure_1a" else len(mus) + 1
    size = round(params["alpha_max"] / params["alpha_step"]) + 1
    x = np.linspace(0, params["alpha_max"], size)
    tol = 1e-12
    ids = [r["curve"] for r in rows]
    alpha = [r["alpha"] for r in rows]
    if not np.array_equal(ids, np.repeat(np.arange(count), size)) or not np.allclose(
        alpha, np.tile(x, count), atol=tol, rtol=0
    ):
        raise ValueError(f"Unexpected curve IDs or alpha grid in {name}")
    y = np.array([r["beta"] for r in rows]).reshape(count, size)
    if (y < 0).any() or (y > 1 - x + tol).any():
        raise ValueError(f"Invalid trade-off values in {name}")
    shape_ok = np.all(np.diff(y) <= tol) and np.all(np.diff(y, n=2) >= -tol)
    if name == "figure_1a":
        # The convex envelope lies below both directional curves.
        mu = mus[0]
        shape_ok &= np.allclose(y[0], 1 - x ** math.exp(-mu), atol=tol, rtol=0)
        shape_ok &= np.allclose(y[1], (1 - x) ** math.exp(mu), atol=tol, rtol=0)
        shape_ok &= np.all(y[2] <= np.minimum(y[0], y[1]) + tol)
        envelopes = y[2:]
    else:
        envelopes = y[:-1]
        shape_ok &= np.allclose(y[-1], 1 - x, atol=tol, rtol=0)
        shape_ok &= np.all(np.diff(envelopes, axis=0) <= tol)

    # B(B(alpha)) = alpha. At epsilon = 0 the central line has intercept 1 - delta.
    errors = []
    for mu, beta in zip(mus, envelopes, strict=True):
        inverse = gum_dp_composition(beta, k, mu)
        delta_zero, _ = high_precision_profile(0, mu, k)
        errors.extend([np.max(np.abs(inverse - x)), abs(np.min(x + beta) - (1 - delta_zero))])
    error = float(max(errors))
    return dict(
        figure=name,
        points=len(rows),
        shape_passed=bool(shape_ok),
        max_identity_error=error,
        passed=bool(shape_ok and error <= tol),
    )


def verify(data, output):
    """Validate computed data using mathematical identities and published values."""
    from lib.selection import high_precision_profile, release_eps

    checks = [check_curves(name, read_csv(data / f"{name}.csv")) for name in MAIN]
    params = PARAMS["appendix"]
    mu, delta = params["mu"], params["delta"]
    ks = params["k"]
    composition = read_csv(data / "figure_B1.csv")
    single = read_csv(data / "figure_B2a.csv")
    peeling = read_csv(data / "figure_B2b.csv")
    certificates = json.loads((data / "certificates.json").read_text())
    for rows in (composition, peeling, certificates):
        if [r["k"] for r in rows] != ks:
            raise ValueError("Unexpected composition grid")
    if [r["epsilon"] for r in single] != params["epsilon_single"]:
        raise ValueError("Unexpected single-release epsilon grid")

    # Invert the composition comparison by a second route, allocating delta directly.
    joint = {}
    profile_errors = []
    bound_errors = []
    for k, row in zip(ks, composition, strict=True):
        joint[k] = row["epsilon_corollary2"]
        value, _ = high_precision_profile(joint[k], mu, k)
        profile_errors.append(abs(value / delta - 1))
        if row["mu"] != mu or row["delta"] != delta:
            raise ValueError("Unexpected privacy parameters in Figure B.1")
        for branch in ("basic", "advanced"):
            expected, _ = release_eps(mu, k, delta, branch)
            bound_errors.append(abs(row[f"epsilon_{branch}"] / expected - 1))
        lower = min(row["epsilon_basic"], row["epsilon_advanced"])
        bound_errors.append(abs(row["epsilon_generic"] / lower - 1))
    gaps = [r["epsilon_generic"] - r["epsilon_corollary2"] for r in composition]
    widening = abs(gaps[0]) <= 1e-10 and all(b > a for a, b in zip(gaps, gaps[1:]))
    checks.append(
        dict(
            figure="figure_B1",
            rows=len(composition),
            max_relative_error=max(bound_errors),
            passed=widening and max(bound_errors) < 1e-8,
        )
    )

    for row in single:
        for field, shift in (("delta_using_assumption", 0), ("delta_general", 2 * mu)):
            value, _ = high_precision_profile(row["epsilon"] - shift, mu, 1)
            profile_errors.append(abs(row[field] / value - 1))
    checks.append(
        dict(
            check="80-digit Decimal profiles for Figures B.1 and B.2(a)",
            points=len(profile_errors),
            max_relative_error=max(profile_errors),
            passed=max(profile_errors) < 1e-9,
        )
    )

    feasible = all(
        math.isclose(row["epsilon_using_assumption"], joint[k], rel_tol=1e-9)
        and row["epsilon_using_assumption"] < row["epsilon_general"]
        and row["epsilon_general"] == cert["epsilon_bound"]
        and cert["epsilon_bound"] >= cert["epsilon_selection"] + cert["epsilon_release"]
        and cert["delta_target"] == delta
        and cert["delta_total_evaluated"] <= delta
        and math.isclose(
            cert["delta_total_evaluated"],
            cert["delta_selection_evaluated"]
            + k * cert["per_round_delta_evaluated"]
            + cert["advanced_slack"],
        )
        for k, row, cert in zip(ks, peeling, certificates, strict=True)
    )
    checks.append(dict(check="B.2(b) privacy certificates", rows=len(peeling), passed=feasible))

    # Only the rounded figures quoted in the response letter are used as test targets.
    reported = {1: (0.435, 0.385), 10: (1.205, 0.816)}
    examples = read_csv(data / "response_q12b.csv")
    matches = [r["k"] for r in examples] == list(reported) and all(
        row["delta_evaluated"] <= delta * (1 + 1e-12)
        and math.isclose(row["epsilon_joint"], joint[row["k"]], rel_tol=1e-9)
        and (round(row["epsilon_separate"], 3), round(row["epsilon_joint"], 3)) == reported[row["k"]]
        for row in examples
    )
    checks.append(dict(check="Q1.2b at three decimal places", rows=len(examples), passed=matches))
    status = "passed" if all(check["passed"] for check in checks) else "failed"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(status=status, checks=checks, response_q12b=examples)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Theory verification {status}. See {output}")
    if status == "failed":
        raise SystemExit(1)


def plot(data, output):
    from lib.plotting import plot_all

    check = plot_all(data, output)
    (output / "plot_validation.json").write_text(json.dumps(check, indent=2) + "\n")
    if any(r["clipped_artists"] for r in check):
        raise SystemExit("Plot label clipping detected")
    shutil.copyfile(data / "response_q12b.csv", output / "response_q12b.csv")
    print(f"Saved five plots and the Q1.2b example to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    calc = commands.add_parser("compute", help="Evaluate all theory curves and bounds")
    calc.add_argument("--output", type=Path, required=True)
    draw = commands.add_parser("plot", help="Draw the theory figures and export Q1.2b")
    draw.add_argument("--data", type=Path, help="Reuse computed data. By default, create OUTPUT/data/")
    draw.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("verify", help="Check curves, privacy bounds and response values")
    check.add_argument("--data", type=Path, help="Directory from compute, otherwise recompute")
    check.add_argument("--output", type=Path, required=True, help="Report file (.json)")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new path")
    if args.command == "compute":
        compute(args.output)
        print(f"Computed panel coordinates and privacy bounds in {args.output}")
    elif args.command == "plot":
        data = args.data or args.output / "data"
        if args.data is None:
            compute(data)
        plot(data, args.output)
    elif args.data:
        verify(args.data, args.output)
    else:
        with TemporaryDirectory() as folder:
            compute(Path(folder))
            verify(Path(folder), args.output)


if __name__ == "__main__":
    main()
