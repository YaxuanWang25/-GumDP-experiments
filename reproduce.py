#!/usr/bin/env python3
"""Reproduce the figures and tables for the GumDP paper and its response letter."""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODULES = ROOT / "experiments"
STUDIES = ("simulation", "realdata", "allocation")
EXTRA_KEY = {"simulation": [], "realdata": ["B"], "allocation": ["rho"]}
# Paper and response-letter grids, counting each shared setting only once.
DESIGNS = {"simulation": (52, 200), "realdata": (104, 1000), "allocation": (22, 200)}
FIGURES = {
    "theory": ("1", "B1", "B2"),
    "simulation": ("2",),
    "realdata": ("3", "B3"),
    "allocation": ("R1",),
}
FORMATS = ("pdf", "png", "svg")


def check_figures(out):
    """Check the complete list of manuscript and response figures before reporting success."""
    expected = {
        out / group / f"figure_{number}.{ext}"
        for group, numbers in FIGURES.items()
        for number in numbers
        for ext in FORMATS
    }
    actual = {p for ext in FORMATS for p in out.glob(f"*/figure_*.{ext}") if p.stat().st_size}
    if actual != expected:
        raise ValueError(f"Missing or empty figures: {expected - actual}. Unexpected: {actual - expected}")
    return sorted(path.relative_to(out).as_posix() for path in actual if path.suffix == ".pdf")


def study_summary(study, folder, calibration=False):
    """Check coverage of the published design independently of any saved outputs."""
    expected, repetitions = DESIGNS[study]
    keys = ["method", "epsilon", "delta", "k", *EXTRA_KEY[study]]
    filename = "calibrations.csv" if calibration else "results.csv"
    table = pd.read_csv(folder / filename, float_precision="round_trip")
    if len(table) != expected or table.duplicated(keys).any():
        raise ValueError(f"Expected {expected} distinct method–setting pairs in {folder / filename}")
    if calibration:
        scales = table[["selection_scale", "release_scale"]].to_numpy()
        if not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError(f"Invalid noise scales in {folder / filename}")
        return {"calibrations": len(table)}
    if not table.repetitions.eq(repetitions).all():
        raise ValueError(f"Expected {repetitions} repetitions per setting in {folder / filename}")
    return {"settings": len(table), "complete_outputs": int(table.repetitions.sum())}


def reproduce(action, out):
    """Use separate processes so module-level RNG and plot settings stay isolated."""
    out.mkdir(parents=True)
    logs = out / "logs"
    logs.mkdir()
    summary = {
        "action": action,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "matplotlib")},
        "studies": {},
    }

    def call(group, task, dest, *args):
        script = MODULES / group / "run.py"
        log = logs / f"{group}-{task}.log"
        command = [sys.executable, "-B", script, task, "--output", dest, *args]
        print(f"  {group}  {task}", flush=True)
        with log.open("w", encoding="utf-8") as f:
            proc = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode:
            print(log.read_text(encoding="utf-8", errors="replace")[-1800:], file=sys.stderr)
            raise SystemExit(f"Failed. See {log}")

    render = action in ("run", "reproduce")
    if action != "calibrate":
        data = out / "data" / "theory"
        call("theory", "compute", data)
        call("theory", "verify", out / "checks" / "theory.json", "--data", data)
        if render:
            call("theory", "plot", out / "theory", "--data", data)

    for study in STUDIES:
        if action == "calibrate":
            call(study, "calibrate", out / study)
            summary["studies"][study] = study_summary(study, out / study, calibration=True)
            continue
        source = out / "data" / study
        call(study, "run", source)
        summary["studies"][study] = study_summary(study, source)
        call(study, "verify", out / "checks" / study, "--input", source, "--privacy")
        if render:
            call(study, "plot", out / study, "--input", source)

    if action != "calibrate":
        # Table R2 uses the same releases as Figures 2 and 3.
        call("bias_variance", "compute", out / "tables", "--input", out / "data")
        call("methods", "export", out / "tables")
    if render:
        summary["figures"] = check_figures(out)

    summary["status"] = "passed"
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Completed. Results in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        nargs="?",
        default="reproduce",
        choices=["reproduce", "verify", "run", "calibrate"],
        help="Recompute, verify and render all results (reproduce or run), "
        "recompute and check without figures (verify), or calculate only noise scales (calibrate).",
    )
    parser.add_argument("--output", type=Path, help="New output folder, default runs/<action>")
    args = parser.parse_args()
    out = (args.output or ROOT / "runs" / args.action).expanduser().resolve()
    if out.exists() or MODULES in out.parents:
        parser.error("Choose a new --output folder outside experiments/.")
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        parser.error("Run without Python optimization flags so all checks are active.")
    os.environ["PYTHONUTF8"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["FIGURE_FORMATS"] = ",".join(FORMATS)
    with tempfile.TemporaryDirectory(prefix="gumdp-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        reproduce(args.action, out)


if __name__ == "__main__":
    main()
