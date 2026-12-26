"""Compute response Table R2 from the simulation and webpage score releases."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ("JG-RNM", "TG-RNM", "GG-RNM", "Laplace-RNM")
METRICS = ("squared_bias", "variance", "mse")
SETTINGS = {
    "simulation": {"epsilon": 0.3, "delta": 1e-5, "k": 25},
    "realdata": {"epsilon": 0.5, "delta": 1e-5, "k": 15, "B": 1},
}
REPETITIONS = {"simulation": 200, "realdata": 1000}
# Digest of the four published Table R2 rows, including method names, without the header.
TABLE_R2_SHA256 = "3bfce2c91a2e7ebeb5bfd3f87c29dccaf7faf05752c310315ba753608daad9b7"


def generate_inputs(directory):
    """Run only the two published settings using the study samplers and seeds."""
    for study, setting in SETTINGS.items():
        script = ROOT.parent / study / "run.py"
        if study == "simulation":
            options = [item for key, value in setting.items() for item in (f"--{key}", str(value))]
        else:
            options = ["--scope", "anchor"]
        subprocess.run(
            [sys.executable, "-B", str(script), "run", *options, "--output", str(directory / study)],
            check=True,
        )


def decompose(directory, study):
    """Compute the three metrics for each method at one reference setting."""
    setting = SETTINGS[study]
    rows = {}
    with (directory / "results.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if all(float(row[key]) == value for key, value in setting.items()):
                method = row["method"]
                if method in rows:
                    raise ValueError(f"Duplicate {study} reference row for {method}")
                rows[method] = row
    if set(rows) != set(METHODS):
        raise ValueError(f"Expected all four methods at {setting} in {directory}")

    for method in METHODS:
        row = rows[method]
        count, k = int(row["repetitions"]), setting["k"]
        if not row.get("trace"):
            raise ValueError(f"Missing trace paths in {directory}. Omit --input to generate releases.")
        path = directory / row["trace"]
        with np.load(path, allow_pickle=False) as trace:
            released = trace["released_scores"]
            truth = trace["true_rank_scores"]
            if count < 1 or released.shape != (count, k) or truth.shape != (k,):
                raise ValueError(f"Unexpected trace dimensions in {path}")
            errors = released - truth
            if not np.isfinite(errors).all():
                raise ValueError(f"Nonfinite errors in {path}")
            per_trial_mse = np.square(errors).mean(axis=1)
            np.testing.assert_allclose(per_trial_mse, trace["mse"], rtol=1e-12)

        # First estimate bias and variance over draws at each rank, then average.
        squared_bias = np.square(errors.mean(axis=0)).mean()
        variance = errors.var(axis=0, ddof=0).mean()
        mse = per_trial_mse.mean()
        np.testing.assert_allclose(squared_bias + variance, mse, rtol=1e-12)
        np.testing.assert_allclose(mse, float(row["mse"]), rtol=1e-12)
        yield dict(
            dataset=study,
            method=method,
            repetitions=count,
            squared_bias=squared_bias,
            variance=variance,
            mse=mse,
        )


def formatted_table(results):
    header = [
        "Method",
        "Simulation bias²",
        "Simulation variance",
        "Simulation MSE",
        "Webpage bias² / 1000",
        "Webpage variance / 1000",
        "Webpage MSE / 1000",
    ]
    table = [header]
    for method in METHODS:
        cells = [method]
        for study, divisor in (("simulation", 1), ("realdata", 1000)):
            record = results[study, method]
            cells.extend(f"{record[key] / divisor:.3f}" for key in METRICS)
        table.append(cells)
    return table


def table_digest(table):
    """Use fixed three-decimal values and LF line endings on every platform."""
    rows = "".join(",".join(row) + "\n" for row in table[1:])
    return hashlib.sha256(rows.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["compute"])
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--input",
        type=Path,
        help="Reuse generated simulation/ and realdata/ runs. By default, generate both settings.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.mkdir(parents=True)
    inputs = args.input
    if inputs is None:
        inputs = args.output / "data"
        generate_inputs(inputs)
    results = {}
    for study in SETTINGS:
        for record in decompose(inputs / study, study):
            results[study, record["method"]] = record

    table = formatted_table(results)
    full = all(row["repetitions"] == REPETITIONS[row["dataset"]] for row in results.values())
    if args.input is None and not full:
        raise ValueError("The generated releases must use the published sample sizes")
    digest = table_digest(table)
    if full and digest != TABLE_R2_SHA256:
        raise ValueError("The computed values differ from Table R2 at display precision")

    with (args.output / "bias_variance.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "method", "repetitions", *METRICS])
        writer.writeheader()
        writer.writerows(results.values())
    with (args.output / "table_R2.csv").open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(table)
    if full:
        # Export the verified snapshot only after the independent digest check.
        with (args.output / "expected.csv").open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream, lineterminator="\n").writerows(table)
    lines = ["| " + " | ".join(row) + " |" for row in table]
    lines.insert(1, "|---|" + "---:|" * 6)
    (args.output / "table_R2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    checks = {
        "passed": True,
        "decompositions_checked": len(results),
        "table_rows_sha256": digest,
        "reference_table_verified": full,
        "published_values_checked": 24 if full else 0,
    }
    (args.output / "validation.json").write_text(
        json.dumps(checks, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Verified all 24 Table R2 values." if full else "Checked decompositions for reduced runs."
    )


if __name__ == "__main__":
    main()
