#!/usr/bin/env python3
"""Reproduce the real-data results displayed in manuscript Figures 3 and B.3.

The default run calibrates and samples the 26 configurations in design.json.
Every command writes to a new output directory.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lib.grouped_engine import simulate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "lib"))

DESIGN = json.loads((HERE / "design.json").read_text())
METHODS = DESIGN["methods"]
KEYS = ["epsilon", "delta", "k", "B"]
DESIGN_ID = DESIGN["design_id"]


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def output_dir(path):
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"Use a new output directory; refusing to overwrite {path}")
    path.mkdir(parents=True)
    return path


def config_key(row):
    return (float(row["epsilon"]), float(row["delta"]), int(row["k"]), int(row["B"]))


def configs(scope):
    if scope == "anchor":
        return [dict(DESIGN["anchor"], B=DESIGN["main_B"])]
    return DESIGN["unique_configurations"]


def selected(table, scope, methods):
    keep = {config_key(c) for c in configs(scope)}
    mask = [
        config_key(row) in keep and row["method"].removesuffix("-RNM") in methods
        for row in table.to_dict("records")
    ]
    return table.loc[mask].copy()


def score_vector():
    path = HERE / "data/scores.npy"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DESIGN["score_file_sha256"]
    h = np.load(path, allow_pickle=False)
    assert len(h) == DESIGN["dimension"] and np.isfinite(h).all()
    return h


def summary_from_per(per):
    return per.groupby(KEYS + ["method"], sort=False, as_index=False).agg(
        prop=("prop", "mean"), mse=("mse", "mean"), repetitions=("repetition", "size")
    )


def make_panels(results, output):
    panels = []
    bounds = []
    for sweep, grid in DESIGN["sweeps"].items():
        for value in grid:
            cfg = dict(DESIGN["anchor"], B=1)
            cfg[sweep] = value
            mask = [config_key(r) == config_key(cfg) for r in results.to_dict("records")]
            p = results.loc[mask].copy()
            p.insert(0, "sweep", sweep)
            p.insert(0, "design_id", DESIGN_ID)
            panels.append(p)
    for B in DESIGN["B"]:
        cfg = dict(DESIGN["anchor"], B=B)
        mask = [config_key(r) == config_key(cfg) for r in results.to_dict("records")]
        p = results.loc[mask].copy()
        p.insert(0, "design_id", DESIGN_ID)
        bounds.append(p)
    pd.concat(panels, ignore_index=True).to_csv(output / "panel_results.csv", index=False)
    pd.concat(bounds, ignore_index=True).to_csv(output / "bound_results.csv", index=False)


def check_run(source, h):
    """Check a complete run against its design, scores and generated trajectories."""
    results = read_csv(source / "results.csv")
    cal = read_csv(source / "calibrations.csv")
    per = read_csv(source / "per_repetition.csv")
    expected = {(config_key(c), m) for c in configs("full") for m in METHODS}
    for df in (results, cal):
        observed = {
            (config_key(r), r["method"].removesuffix("-RNM")) for r in df.to_dict("records")
        }
        assert observed == expected and len(df) == len(expected)
    assert results.repetitions.nunique() == 1
    n = int(results.repetitions.iloc[0])
    assert n > 0
    assert (
        len(per) == len(expected) * n and not per.duplicated(KEYS + ["method", "repetition"]).any()
    )
    assert set(per.repetition) == set(range(1, n + 1))
    assert results.repetitions.eq(n).all()
    assert per.prop.between(0, 1).all() and (per.mse >= 0).all()
    agg = summary_from_per(per)
    joined = results.merge(
        agg, on=KEYS + ["method"], suffixes=("_recorded", "_replayed"), validate="one_to_one"
    )
    assert len(joined) == len(expected) and joined.repetitions_replayed.eq(n).all()
    for metric in ["prop", "mse"]:
        np.testing.assert_allclose(
            joined[metric + "_recorded"], joined[metric + "_replayed"], rtol=3e-14, atol=1e-12
        )
    panel = read_csv(source / "panel_results.csv")
    bound = read_csv(source / "bound_results.csv")
    assert len(panel) == len(METHODS) * sum(map(len, DESIGN["sweeps"].values())) and len(
        bound
    ) == len(METHODS) * len(DESIGN["B"])
    for sweep, grid in DESIGN["sweeps"].items():
        p = panel[panel.sweep.eq(sweep)]
        assert len(p) == len(METHODS) * len(grid) and set(p[sweep]) == set(grid) and p.B.eq(1).all()
        for name, value in DESIGN["anchor"].items():
            if name != sweep:
                assert p[name].eq(value).all()
    assert set(bound.B) == set(DESIGN["B"])
    for name, value in DESIGN["anchor"].items():
        assert bound[name].eq(value).all()
    assert not panel.duplicated(["sweep", *KEYS, "method"]).any()
    assert not bound.duplicated(KEYS + ["method"]).any()
    for df in [panel, bound]:
        merged = df.merge(
            results, on=KEYS + ["method"], suffixes=("_panel", "_unique"), validate="many_to_one"
        )
        assert len(merged) == len(df)
        for name in ["prop", "mse", "selection_scale", "release_scale", "repetitions"]:
            np.testing.assert_array_equal(merged[name + "_panel"], merged[name + "_unique"])
    assert results.selection_seed.eq(DESIGN["selection_seed_base"] + results.k).all()
    assert results.release_seed.eq(DESIGN["release_seed_base"] + results.k).all()
    assert results.identity_seed.eq(DESIGN["identity_seed_base"] + results.k).all()
    scales = results.copy()
    scales["method"] = scales.method.str.removesuffix("-RNM")
    scales = scales.merge(
        cal, on=KEYS + ["method"], suffixes=("_run", "_cal"), validate="one_to_one"
    )
    assert len(scales) == len(expected)
    for name in ["selection_scale", "release_scale"]:
        np.testing.assert_array_equal(scales[name + "_run"], scales[name + "_cal"])
    assert (cal.certified_delta_upper <= cal.delta).all() and (
        cal.verified_delta_upper <= cal.delta
    ).all()
    trace_dir = source / "traces"
    paths = sorted(trace_dir.glob("*.npz"))
    if len(paths) != len(expected) or "trace" not in results:
        raise ValueError(f"Expected a complete run with {len(expected)} traces in {trace_dir}")
    trace_report = []
    for path in paths:
        match = results[results.trace.eq("traces/" + path.name)]
        assert len(match) == 1
        row = match.iloc[0]
        k = int(row.k)
        with np.load(path, allow_pickle=False) as trace:
            indices = trace["indices"]
            released = trace["released_scores"]
            assert indices.shape == released.shape == (n, k)
            assert np.all((indices >= 0) & (indices < len(h)))
            assert np.all(np.diff(np.sort(indices, axis=1), axis=1) > 0)
            truth = h[np.argsort(-h, kind="stable")[:k]]
            np.testing.assert_array_equal(trace["true_rank_scores"], truth)
            np.testing.assert_array_equal(trace["selected_true_scores"], h[indices])
            error = released - truth
            mse = (error**2).mean(axis=1)
            prop = np.isin(indices, np.argsort(-h, kind="stable")[:k]).mean(axis=1)
            np.testing.assert_array_equal(trace["mse"], mse)
            np.testing.assert_array_equal(trace["prop"], prop)
            pp = per[
                (per.method == row.method)
                & (per.epsilon == row.epsilon)
                & (per.delta == row.delta)
                & (per.k == row.k)
                & (per.B == row.B)
            ].sort_values("repetition")
            np.testing.assert_allclose(mse, pp.mse, rtol=2e-15, atol=1e-10)
            np.testing.assert_array_equal(prop, pp.prop)
        trace_report.append(dict(file=path.name, method=row.method, passed=True))
    assert len(trace_report) == len(expected)
    report = dict(
        unique_configurations=len(configs("full")),
        method_settings=len(expected),
        panel_rows=len(panel),
        bound_rows=len(bound),
        per_repetition_rows=len(per),
        means_recomputed=True,
        traces_checked=trace_report,
        all_raw_trajectories_included=(len(trace_report) == len(expected)),
        data_sha256=DESIGN["score_file_sha256"],
    )
    return report, agg


def sample(h, rows, n, output):
    """Generate the requested releases and save their trajectories and metrics."""
    assert not rows.duplicated(KEYS + ["method"]).any()
    assert np.isfinite(rows[["selection_scale", "release_scale"]]).all().all()
    assert (rows[["selection_scale", "release_scale"]] > 0).all().all()
    assert rows.d.eq(DESIGN["dimension"]).all() and rows.sensitivity.eq(rows.B).all()
    assert (rows.certified_delta_upper <= rows.delta).all()
    rows.to_csv(output / "calibrations.csv", index=False)
    records = []
    per = []
    (output / "traces").mkdir()
    for row in rows.to_dict("records"):
        method = row["method"]
        k = int(row["k"])
        B = int(row["B"])
        name = f"e{row['epsilon']:g}_delta{row['delta']:.0e}_k{k}_B{B}_{method}.npz"
        trace = simulate(
            h,
            k,
            n,
            method + "-RNM",
            row["selection_scale"],
            row["release_scale"],
            selection_seed=DESIGN["selection_seed_base"] + k,
            release_seed=DESIGN["release_seed_base"] + k,
            identity_seed=DESIGN["identity_seed_base"] + k,
            batch=DESIGN["batch"],
        )
        trace["true_rank_scores"] = h[np.argsort(-h, kind="stable")[:k]]
        trace["selected_true_scores"] = h[trace["indices"]]
        np.savez_compressed(output / "traces" / name, **trace)
        records.append(
            dict(
                epsilon=row["epsilon"],
                delta=row["delta"],
                k=k,
                B=B,
                method=method + "-RNM",
                prop=float(trace["prop"].mean()),
                mse=float(trace["mse"].mean()),
                selection_scale=row["selection_scale"],
                release_scale=row["release_scale"],
                repetitions=n,
                selection_seed=DESIGN["selection_seed_base"] + k,
                release_seed=DESIGN["release_seed_base"] + k,
                identity_seed=DESIGN["identity_seed_base"] + k,
                trace="traces/" + name,
            )
        )
        per.extend(
            dict(
                epsilon=row["epsilon"],
                delta=row["delta"],
                k=k,
                B=B,
                method=method + "-RNM",
                repetition=i + 1,
                prop=float(trace["prop"][i]),
                mse=float(trace["mse"][i]),
            )
            for i in range(n)
        )
        print("Completed", len(records), "/", len(rows), name, flush=True)
    results = pd.DataFrame(records)
    results.to_csv(output / "results.csv", index=False)
    pd.DataFrame(per).to_csv(output / "per_repetition.csv", index=False)
    make_panels(results, output)


def compute_calibrations(scope, methods):
    """Compute and verify one pair of scales per method and configuration."""
    from accounting import calibrate

    records = []
    checks = []
    for cfg in configs(scope):
        for method in methods:
            row, check = calibrate(cfg, method)
            records.append(row)
            checks.append(dict(**row, verification=check))
            print("Calibrated", method, config_key(cfg), flush=True)
    return pd.DataFrame(records), checks


def run(output, scope="full", methods=METHODS, repetitions=DESIGN["repetitions"], calibrations=None):
    started = time.monotonic()
    h = score_vector()
    if calibrations is None:
        rows, _ = compute_calibrations(scope, methods)
    else:
        rows = selected(read_csv(calibrations), scope, methods)
    assert len(rows) == len(configs(scope)) * len(methods)
    sample(h, rows, repetitions, output)
    dump(
        output / "run_info.json",
        dict(
            repetitions=repetitions,
            scope=scope,
            methods=methods,
            batch=DESIGN["batch"],
            configuration_count=len(configs(scope)),
            calibration_source=calibrations.name if calibrations else "computed",
            seconds=time.monotonic() - started,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["plot", "replay", "verify", "run", "calibrate"]:
        p = sub.add_parser(name)
        p.add_argument("--output", type=Path, required=True, help="New, non-existing directory.")
        if name in ["plot", "replay", "verify"]:
            p.add_argument(
                "--input", type=Path,
                help="Reuse a full run. By default, generate one under OUTPUT/data/.",
            )
        if name in ["run", "calibrate"]:
            p.add_argument("--scope", choices=["full", "anchor"], default="full")
            p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
        if name == "run":
            p.add_argument("--repetitions", type=int, default=DESIGN["repetitions"])
            p.add_argument(
                "--calibrations", type=Path,
                help="Reuse a calibration CSV. By default, compute scales from design.json.",
            )
        if name == "verify":
            p.add_argument(
                "--privacy",
                action="store_true",
                help="Re-evaluate the stored privacy bounds, including TG proof-split checks.",
            )
    args = parser.parse_args()
    if getattr(args, "repetitions", 1) < 1:
        parser.error("--repetitions must be positive")
    output = output_dir(args.output)
    if args.command == "run":
        run(output, args.scope, args.methods, args.repetitions, args.calibrations)
        return
    if args.command == "calibrate":
        from accounting import clean

        rows, checks = compute_calibrations(args.scope, args.methods)
        rows.to_csv(output / "calibrations.csv", index=False)
        dump(output / "calibration_checks.json", clean(dict(rows=len(rows), certificates=checks)))
        return

    source = args.input
    if source is None:
        source = output_dir(output / "data")
        run(source)
    if args.command == "plot":
        import plot_bound
        import plot_main

        plot_main.draw(source / "panel_results.csv", output, DESIGN)
        plot_bound.draw(source / "bound_results.csv", output)
    else:
        h = score_vector()
        report, agg = check_run(source, h)
        report["traces_generated"] = args.input is None
        if args.command == "verify" and args.privacy:
            from accounting import clean, verify

            checks = [
                dict(**row, verification=verify(row))
                for row in read_csv(source / "calibrations.csv").to_dict("records")
            ]
            dump(output / "privacy_checks.json", clean(checks))
            report["privacy_bounds_recomputed"] = True
        agg.to_csv(output / "replayed_results.csv", index=False)
        dump(output / "validation.json", report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
