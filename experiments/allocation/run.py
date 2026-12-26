#!/usr/bin/env python3
"""Reproduce the stage-allocation experiment in response Figure R1."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())
KEYS = ["method", "epsilon", "delta", "k", "rho"]
SCALES = ["selection_scale", "release_scale", "certified_delta_upper"]
METRICS = ["prop", "mse"]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT.parent))

from lib import experiment  # noqa: E402
from lib.calibration import calibrate  # noqa: E402
from synthetic_scores import study_scores  # noqa: E402


def settings():
    for method in CONFIG["methods"]:
        for rho in [None] if method == "JG-RNM" else CONFIG["rho"]:
            yield method, rho


def load_grid(path, repetitions=None):
    """Check the complete design, with one row for the allocation-free method."""
    data = pd.read_csv(path, float_precision="round_trip")
    expected = pd.DataFrame(
        [
            (method, CONFIG["epsilon"], CONFIG["delta"], CONFIG["k"], rho)
            for method, rho in settings()
        ],
        columns=KEYS,
    )
    columns = KEYS.copy()
    if repetitions is not None:
        expected = expected.loc[expected.index.repeat(repetitions)].copy()
        expected["repetition"] = np.tile(np.arange(1, repetitions + 1), len(list(settings())))
        columns.append("repetition")

    def sort(frame):
        return frame.sort_values(columns).reset_index(drop=True)

    pd.testing.assert_frame_equal(sort(data[columns]), sort(expected), check_exact=True)
    return data


def compute_scales():
    """Calibrate all settings using only the public design parameters."""
    scales = pd.DataFrame([calibrate(method, rho, CONFIG) for method, rho in settings()])
    check_scales(scales)
    return scales


def check_scales(scales, recompute=False):
    if not np.all(np.isfinite(scales[SCALES])) or (scales[SCALES] <= 0).any().any():
        raise ValueError("Invalid scale or privacy bound")
    if (scales.certified_delta_upper > CONFIG["delta"]).any():
        raise ValueError("The recorded delta exceeds the target")
    if recompute:
        computed = compute_scales().set_index(KEYS)[SCALES].sort_index()
        recorded = scales.set_index(KEYS)[SCALES].sort_index()
        pd.testing.assert_index_equal(computed.index, recorded.index)
        np.testing.assert_allclose(computed, recorded, rtol=2e-9, atol=0)


def trace_name(method, rho):
    return f"{method}.npz" if method == "JG-RNM" else f"{method}_rho{rho:.1f}.npz"


def simulate(output, scales, n, h):
    (output / "traces").mkdir()
    scales.to_csv(output / "calibrations.csv", index=False)
    rows, records = [], []
    for row in scales.to_dict("records"):
        idx, scores, prop, mse = experiment.simulate(h, row, CONFIG, n)
        np.savez_compressed(
            output / "traces" / trace_name(row["method"], row["rho"]),
            indices=idx,
            released_scores=scores,
            prop=prop,
            mse=mse,
        )
        key = {col: row[col] for col in KEYS}
        rows.append(dict(**key, repetitions=n, prop=prop.mean(), mse=mse.mean()))
        records.append(
            pd.DataFrame(dict(**key, repetition=np.arange(1, n + 1), prop=prop, mse=mse))
        )
    pd.DataFrame(rows).to_csv(output / "results.csv", index=False)
    pd.concat(records, ignore_index=True).to_csv(output / "per_repetition.csv", index=False)


def check_traces(source, records, n, h):
    """Recompute both metrics from the ordered releases of each repetition."""
    k = CONFIG["k"]
    top = np.argsort(-h, kind="stable")[:k]
    paths = source / "traces"
    if {p.name for p in paths.glob("*.npz")} != {trace_name(*s) for s in settings()}:
        raise ValueError(f"Missing or unexpected trajectory files in {paths}")
    for (method, rho), rows in records.groupby(["method", "rho"], dropna=False):
        path = paths / trace_name(method, rho)
        with np.load(path, allow_pickle=False) as trace:
            idx, scores = trace["indices"], trace["released_scores"]
            if idx.shape != (n, k) or scores.shape != (n, k) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid ordered releases in {path}")
            if (
                not np.issubdtype(idx.dtype, np.integer)
                or (idx < 0).any()
                or (idx >= len(h)).any()
                or (np.diff(np.sort(idx, axis=1)) == 0).any()
            ):
                raise ValueError(f"Invalid selected indices in {path}")
            prop = np.isin(idx, top).mean(axis=1)
            mse = np.square(scores - h[top]).mean(axis=1)
            rows = rows.sort_values("repetition")
            for metric, values in (("prop", prop), ("mse", mse)):
                np.testing.assert_allclose(trace[metric], values, rtol=2e-12, atol=2e-12)
                np.testing.assert_allclose(rows[metric], values, rtol=2e-12, atol=2e-12)


def check_figure(summaries):
    """Check the rankings and rounded MSE ratios reported in Q2.4b."""
    jg = summaries[summaries.method == "JG-RNM"].iloc[0]
    baselines = summaries[summaries.method != "JG-RNM"].sort_values("rho")
    if not (baselines.mse > jg.mse).all():
        raise ValueError("The MSE ranking differs from Figure R1")
    higher = baselines[baselines.prop > jg.prop]
    if list(zip(higher.method, higher.rho)) != [("TG-RNM", 0.7), ("TG-RNM", 0.8)]:
        raise ValueError("The recovery ranking differs from Figure R1")
    ratios = {str(r.rho): float(r.mse / jg.mse) for r in higher.itertuples()}
    if [round(value, 2) for value in ratios.values()] != [2.21, 3.70]:
        raise ValueError("The TG-RNM to JG-RNM MSE ratios differ from Q2.4b")
    return ratios


def verify(source, output, privacy, h):
    summaries = load_grid(source / "results.csv")
    counts = summaries.repetitions.unique()
    if len(counts) != 1 or counts[0] <= 0 or counts[0] != int(counts[0]):
        raise ValueError("All methods require the same positive repetition count")
    n = int(counts[0])
    records = load_grid(source / "per_repetition.csv", n)
    scales = load_grid(source / "calibrations.csv")
    check_scales(scales, recompute=privacy)
    check_traces(source, records, n, h)
    if not records.prop.between(0, 1).all() or not (records.mse >= 0).all():
        raise ValueError("Invalid utility metrics")
    if not np.isfinite(records[METRICS]).all().all():
        raise ValueError("Metrics must be finite")
    means = records.groupby(KEYS, dropna=False)[METRICS].mean().sort_index()
    expected = summaries.set_index(KEYS)[METRICS].sort_index()
    np.testing.assert_allclose(means, expected, rtol=2e-13, atol=1e-13)
    report = dict(
        passed=True,
        settings=len(means),
        repetitions=n,
        complete_outputs=len(records),
        fixed_scores_verified=True,
        privacy_checked=privacy,
        maximum_mean_absolute_difference=float((means - expected).abs().max().max()),
        metrics_recomputed_from_releases=True,
        figure_R1_claims_checked=n == CONFIG["repetitions"],
    )
    if n == CONFIG["repetitions"]:
        report["tg_to_jg_mse_ratio"] = check_figure(summaries)
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "verify", "plot", "calibrate"])
    parser.add_argument("--output", required=True, type=Path, help="New or empty directory")
    parser.add_argument("--input", type=Path, help="plot/verify: results directory")
    parser.add_argument("--calibrations", type=Path, help="run: recalibrated CSV")
    parser.add_argument("--repetitions", type=int, help="run: defaults to 200")
    parser.add_argument("--privacy", action="store_true", help="verify: also recompute scales")
    args = parser.parse_args()
    if args.repetitions is not None and (args.repetitions < 1 or args.action != "run"):
        parser.error("--repetitions requires run and a positive integer")
    if args.input and args.action not in ("plot", "verify"):
        parser.error("--input requires plot or verify")
    if args.privacy and args.action != "verify":
        parser.error("--privacy requires verify")
    if args.calibrations and args.action != "run":
        parser.error("--calibrations requires run")
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Supply a new or empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    if args.action == "calibrate":
        scales = compute_scales()
        scales.to_csv(output / "calibrations.csv", index=False)
        print(f"Calibrated {len(scales)} settings.")
        return

    source = args.input
    if source is None:
        source = output if args.action == "run" else output / "data"
        source.mkdir(exist_ok=True)
        h = study_scores(CONFIG, source, create=True)
        if args.calibrations:
            scales = load_grid(args.calibrations)
            check_scales(scales, recompute=True)
        else:
            scales = compute_scales()
        simulate(source, scales, args.repetitions or CONFIG["repetitions"], h)
    else:
        h = study_scores(CONFIG, source, create=False)
    summaries = verify(source, output, args.privacy, h)
    if args.action == "plot":
        from lib.plotting import plot

        plot(summaries, output, CONFIG)


if __name__ == "__main__":
    main()
