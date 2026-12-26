#!/usr/bin/env python3
"""Reproduce Figure 3 on a fixed vector of simulated scores."""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from lib import experiment

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from synthetic_scores import study_scores  # noqa: E402

CONFIG = json.loads((ROOT / "config.json").read_text())
KEYS = ["method", "epsilon", "delta", "k"]


def dump(path, value):
    path.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item() if hasattr(x, "item") else str(x),
        )
        + "\n"
    )


def load_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def grid():
    """Vary one coordinate at a time and sample the common setting only once."""
    settings = set()
    for name, values in CONFIG["sweeps"].items():
        for value in values:
            cfg = {**CONFIG["anchor"], name: value}
            settings.add((cfg["epsilon"], cfg["delta"], cfg["k"]))
    return pd.DataFrame(
        [
            dict(method=m, base_method=m.removesuffix("-RNM"), epsilon=e, delta=d, k=k)
            for e, d, k in sorted(settings)
            for m in CONFIG["methods"]
        ]
    )


def key_set(frame):
    return set(frame[KEYS].itertuples(index=False, name=None))


def subset(frame, args):
    out = frame[frame.method.isin(CONFIG["methods"])]
    for key in KEYS[1:]:
        value = getattr(args, key, None)
        if value is not None:
            if key not in out:
                raise ValueError(f"{key} is not varied in this experiment")
            out = out[np.isclose(out[key], value, rtol=1e-12, atol=0)]
    if args.methods:
        out = out[out.method.isin(args.methods)]
    if args.max_settings is not None:
        out = out.head(args.max_settings)
    if out.empty:
        raise ValueError("No displayed settings match the requested filters")
    return out.copy()


def keys_equal(frame, row):
    mask = frame.method.eq(row["method"]).to_numpy(copy=True)
    for key in KEYS[1:]:
        val = row[key]
        mask &= (
            frame[key].isna().to_numpy()
            if pd.isna(val)
            else np.isclose(frame[key], val, rtol=1e-12, atol=0)
        )
    return frame.loc[mask]


def trace_name(row):
    return f"m{CONFIG['m1']}_a{CONFIG['a']:g}_e{row['epsilon']:g}_d{row['delta']:.0e}_k{int(row['k'])}_{row['method'].replace(' ', '_')}.npz"


def validate_trace(z, h, n, k):
    idx = z["indices"]
    released = z["released_scores"]
    assert idx.shape == released.shape == (n, k)
    assert np.issubdtype(idx.dtype, np.integer)
    assert np.all((idx >= 0) & (idx < len(h)))
    assert np.all(np.diff(np.sort(idx, axis=1), axis=1) > 0)
    assert np.isfinite(released).all()
    v = experiment.trace_metrics(h, idx, released)
    for key in ("true_rank_scores", "selected_true_scores", "prop", "mse", "sse"):
        np.testing.assert_allclose(v[key], z[key], rtol=2e-13, atol=1e-13)
    return v


def check_repetitions(frame, row, z, n):
    """Match each draw by setting and repetition number."""
    expected = keys_equal(frame, row).sort_values("repetition")
    np.testing.assert_array_equal(expected.repetition, np.arange(1, n + 1))
    for metric in ("prop", "mse", "sse"):
        values = expected[metric].to_numpy()
        np.testing.assert_allclose(z[metric], values, rtol=2e-12, atol=2e-12)


def check_scales(rows):
    scales = rows[["selection_scale", "release_scale"]].to_numpy()
    assert np.isfinite(scales).all() and (scales > 0).all()
    equal = rows[rows.method != "GG-RNM"]
    np.testing.assert_array_equal(equal.selection_scale, equal.release_scale)
    if "base_method" in rows:
        assert rows.base_method.eq(rows.method.str.removesuffix("-RNM")).all()
    if "certified_delta_upper" in rows:
        assert rows.certified_delta_upper.between(0, rows.delta).all()


def summary(row, z, n):
    out = dict(row)
    out.update(
        m1=CONFIG["m1"],
        a=CONFIG["a"],
        d=CONFIG["d"],
        sensitivity=CONFIG["Delta_h"],
        repetitions=n,
        score_seed=CONFIG["score_seed"],
    )
    k = int(row["k"])
    out.update(
        selection_seed=CONFIG["selection_seed_base"] + k,
        release_seed=CONFIG["release_seed_base"] + k,
        recovery_hits=round(z["prop"].sum() * k),
    )
    out.update(trace="traces/" + trace_name(row))
    for metric in ("prop", "mse", "sse"):
        out[metric] = float(z[metric].mean())
        if metric != "sse":
            out[metric + "_mcse"] = float(z[metric].std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    reps = []
    for i in range(n):
        reps.append(
            {
                **{k: row[k] for k in KEYS},
                "repetition": i + 1,
                **{m: float(z[m][i]) for m in ("prop", "mse", "sse")},
            }
        )
    return out, reps


def verify_or_replay(args, output, source, config):
    replay = args.action == "replay"
    if replay:
        (output / "traces").mkdir()
    h = study_scores(CONFIG, source, create=False)
    results = load_csv(source / "results.csv")
    reps = load_csv(source / "per_repetition.csv")
    cal = load_csv(source / "calibrations.csv")
    expected = key_set(grid())
    if "run_settings" in config:
        selected = key_set(pd.DataFrame(config["run_settings"]))
        assert selected <= expected
        expected = selected
    for table in (cal, results, reps):
        assert key_set(table) == expected
    assert len(cal) == len(results) == len(expected)
    check_scales(cal)
    check_scales(results)
    assert results.repetitions.eq(config["repetitions"]).all()
    assert len(reps) == len(results) * config["repetitions"]
    assert not reps.duplicated(KEYS + ["repetition"]).any()
    results = subset(results, args)
    rows = []
    new_reps = []
    max_error = 0.0
    outputs = 0
    privacy_checks = []
    for row in results.to_dict("records"):
        k = int(row["k"])
        n = int(row["repetitions"])
        cr = keys_equal(cal, row)
        assert len(cr) == 1
        for key in ("selection_scale", "release_scale"):
            np.testing.assert_allclose(row[key], cr.iloc[0][key], rtol=1e-14)
        assert row["trace"] == "traces/" + trace_name(row)
        with np.load(source / row["trace"], allow_pickle=False) as f:
            z = {key: f[key] for key in f.files}
        v = validate_trace(z, h, n, k)
        check_repetitions(reps, row, v, n)
        for metric in ("prop", "mse"):
            err = abs(float(v[metric].mean()) - row[metric])
            max_error = max(max_error, err)
            np.testing.assert_allclose(v[metric].mean(), row[metric], rtol=2e-13, atol=1e-13)
        if args.privacy:
            from lib.calibration import bound_at_saved_scale

            bound = float(bound_at_saved_scale(row, CONFIG))
            assert bound <= row["delta"]
            privacy_checks.append(
                dict(
                    method=row["method"],
                    epsilon=row["epsilon"],
                    delta=row["delta"],
                    k=k,
                    recomputed_delta=bound,
                )
            )
        r, pr = summary(row, v, n)
        for key in ("score_seed", "selection_seed", "release_seed", "recovery_hits"):
            assert r[key] == row[key]
        for key in ("prop_mcse", "mse_mcse", "sse"):
            np.testing.assert_allclose(r[key], row[key], rtol=2e-12, atol=2e-12)
        if replay:
            np.savez_compressed(output / r["trace"], **v)
        rows.append(r)
        new_reps.extend(pr)
        outputs += n
    report = dict(
        passed=True,
        settings=len(rows),
        complete_outputs=outputs,
        traces_generated=args.input is None,
        fixed_scores_verified=True,
        metrics_recomputed_from_complete_outputs=True,
        per_repetition_csv_verified=True,
        calibration_scales_unchanged=True,
        maximum_mean_absolute_difference=max_error,
        privacy_checks=privacy_checks,
    )
    dump(output / "validation.json", report)
    if replay:
        np.save(output / "scores.npy", h, allow_pickle=False)
        save_config(output, results, config["repetitions"])
        pd.DataFrame(rows).to_csv(output / "results.csv", index=False)
        pd.DataFrame(new_reps).to_csv(output / "per_repetition.csv", index=False)
        selected = pd.concat(
            [keys_equal(cal, row) for row in results.to_dict("records")], ignore_index=True
        )
        selected.to_csv(output / "calibrations.csv", index=False)
    print(json.dumps({k: v for k, v in report.items() if k != "privacy_checks"}))


def save_config(output, rows, n):
    config = dict(CONFIG, repetitions=n)
    if len(rows) != len(grid()):
        config["run_settings"] = rows[KEYS].to_dict("records")
    dump(output / "config.json", config)
    return config


def calibration_table(args, output):
    """Calibrate the requested settings or reuse an explicit scale table."""
    from lib import calibration

    if args.calibrations is None:
        rows = subset(grid(), args)
        records = [calibration.calibrate(row, CONFIG) for row in rows.to_dict("records")]
        rows = pd.DataFrame(records)
    else:
        rows = subset(load_csv(args.calibrations), args)
        if rows.duplicated(KEYS).any() or not key_set(rows) <= key_set(grid()):
            raise ValueError("The supplied calibration table has unexpected or duplicate settings")
    check_scales(rows)
    if args.calibrations is not None:
        for row in rows.to_dict("records"):
            assert calibration.bound_at_saved_scale(row, CONFIG) <= row["delta"]
    rows.to_csv(output / "calibrations.csv", index=False)
    return rows


def run(args, output):
    h = study_scores(CONFIG, output, create=True)
    rows = calibration_table(args, output)
    n = args.repetitions or CONFIG["repetitions"]
    config = save_config(output, rows, n)
    records = []
    reps = []
    (output / "traces").mkdir()
    for row in rows.to_dict("records"):
        z = experiment.simulate(h, row, CONFIG, n)
        validate_trace(z, h, n, int(row["k"]))
        np.savez_compressed(output / "traces" / trace_name(row), **z)
        rec, pr = summary(row, z, n)
        records.append(rec)
        reps.extend(pr)
        print(
            f"ran {row['method']} epsilon={row['epsilon']:g}, delta={row['delta']:g}, k={int(row['k'])}, n={n}",
            flush=True,
        )
    pd.DataFrame(records).to_csv(output / "results.csv", index=False)
    pd.DataFrame(reps).to_csv(output / "per_repetition.csv", index=False)
    dump(
        output / "validation.json",
        dict(
            passed=True,
            settings=len(records),
            repetitions=n,
            complete_outputs=len(reps),
            fixed_scores_verified=True,
            metrics_recomputed_from_complete_outputs=True,
        ),
    )
    return config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plot", "replay", "run", "calibrate", "verify"])
    ap.add_argument(
        "--output",
        required=True,
        type=Path,
        help="A new or empty output directory",
    )
    ap.add_argument(
        "--input",
        type=Path,
        help="Reuse a generated directory for plot, replay or verify. Otherwise sample locally.",
    )
    ap.add_argument(
        "--calibrations",
        type=Path,
        help="Reuse a calibration CSV for run. By default the scales are computed from config.json.",
    )
    ap.add_argument(
        "--repetitions", type=int, help="run only; default 200, smaller values are smoke checks"
    )
    ap.add_argument(
        "--methods", nargs="+", choices=CONFIG["methods"], help="Method names from Figure 3"
    )
    for key, tp in [("epsilon", float), ("delta", float), ("k", int)]:
        ap.add_argument("--" + key, type=tp)
    ap.add_argument(
        "--max-settings",
        type=int,
        help="Optional deterministic prefix for a quick computation check",
    )
    ap.add_argument(
        "--privacy",
        action="store_true",
        help="verify/replay: additionally evaluate simulation accountants at recorded scales",
    )
    args = ap.parse_args()
    if args.input and args.action not in ("plot", "replay", "verify"):
        ap.error("--input requires plot, replay or verify")
    if args.calibrations and args.action != "run":
        ap.error("--calibrations requires run")
    if args.repetitions is not None and (args.repetitions < 1 or args.action != "run"):
        ap.error("--repetitions requires run and a positive integer")
    if args.max_settings is not None and args.max_settings < 1:
        ap.error("--max-settings must be positive")
    output = args.output.resolve()
    if output in [ROOT, ROOT / "data", ROOT / "lib"]:
        ap.error("Use a separate new output directory")
    if output.exists() and any(output.iterdir()):
        ap.error("Output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    dump(
        output / "environment.json",
        dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            action=args.action,
            experiment=CONFIG["experiment"],
        ),
    )
    if args.action == "calibrate":
        rows = calibration_table(args, output)
        save_config(output, rows, CONFIG["repetitions"])
        print(f"Calibrated {len(rows)} method and setting pairs.")
        return
    if args.action == "run":
        run(args, output)
        return

    if args.input is None:
        source = output / "data"
        source.mkdir()
        config = run(args, source)
    else:
        source = args.input.resolve()
        config = json.loads((source / "config.json").read_text())
        for key, value in CONFIG.items():
            if key == "score_sha256_9dp" and key not in config:
                continue
            if key != "repetitions" and config[key] != value:
                raise ValueError(f"The input configuration differs at {key}")
    dump(output / "config.json", config)
    verify_or_replay(args, output, source, config)
    if args.action == "plot":
        from lib.plotting import plot

        plot(source, output, config)


if __name__ == "__main__":
    main()
