"""Plot the reported Figure B.3 contribution-bound comparison."""

import hashlib
import json
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

ROOT = None
SOURCE = None
FIXED = {}
W, H, FONT = 1.25, 1.20, 8.0
METHODS = ["JG-RNM", "TG-RNM", "Laplace-RNM", "GG-RNM"]
COLORS = dict(zip(METHODS, ["#AD244B", "#705A92", "#238A8D", "#C88A25"]))
MARKERS = dict(zip(METHODS, ["o", "s", "^", "v"]))
BGRID = [1, 2, 5, 10, 15, 20, 30, 50]
MAJORS = [1, 2, 5, 10, 20, 50]
MINORS = [15, 30]
REPORTS = []


def setup():
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": FONT,
            "axes.labelsize": FONT,
            "axes.titlesize": FONT,
            "xtick.labelsize": FONT,
            "ytick.labelsize": FONT,
            "legend.fontsize": FONT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#243746",
            "xtick.color": "#243746",
            "ytick.color": "#243746",
            "axes.edgecolor": "#9DA9B4",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style(ax, metric):
    ax.set_xscale("log")
    ax.set_xticks(MAJORS)
    ax.set_xticklabels([str(v) for v in MAJORS])
    ax.xaxis.set_minor_locator(FixedLocator(MINORS))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(min(BGRID) / 1.12, max(BGRID) * 1.12)
    ax.set_xlabel(r"$B$")
    ax.grid(axis="y", color="#E0E5E9", lw=0.8)
    if metric != "prop":
        ax.set_yscale("log")
    ax.tick_params(axis="both", which="major", labelsize=FONT, length=2.5, width=0.6, pad=2)
    ax.tick_params(axis="both", which="minor", length=1.4, width=0.45)
    ax.xaxis.labelpad = 3
    ax.yaxis.labelpad = 3
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    if metric == "prop":
        ax.set_ylim(0, 1.025)
    else:
        ax.margins(y=0.08)


def add_line(ax, values, metric, method):
    ls = "-"
    (line,) = ax.plot(
        values.B,
        values[metric],
        color=COLORS[method],
        marker=MARKERS[method],
        ls=ls,
        lw=1.0 if method == "JG-RNM" else 0.8,
        ms=2.6,
        label=method,
        zorder=5 if method == "JG-RNM" else 3,
    )
    np.testing.assert_array_equal(line.get_xdata(), values.B.to_numpy())
    np.testing.assert_array_equal(line.get_ydata(), values[metric].to_numpy())
    return dict(
        method=method,
        metric=metric,
        points=len(values),
        x=values.B.tolist(),
        y=values[metric].tolist(),
    )


def finish(fig, name, checks, ncol):
    handles, labels = fig.axes[0].get_legend_handles_labels()
    width, height = fig.get_size_inches()
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.025 / height),
        ncol=ncol,
        frameon=False,
        fontsize=FONT,
        handlelength=1.6,
        handletextpad=0.35,
        columnspacing=0.9,
        labelspacing=0.35,
        borderaxespad=0.0,
    )
    for line in legend.get_lines():
        line.set_linewidth(0.9)
        line.set_markersize(2.6)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    geometry = []
    legendbox = legend.get_window_extent(renderer)
    assert fig.bbox.contains(legendbox.x0, legendbox.y0) and fig.bbox.contains(
        legendbox.x1, legendbox.y1
    )
    for ax in fig.axes:
        p = ax.get_position()
        np.testing.assert_allclose([p.width * width, p.height * height], [W, H], rtol=0, atol=1e-12)
        geometry.append([p.x0 * width, p.y0 * height, p.width * width, p.height * height])
        assert ax.get_title() == ""
        tight = ax.get_tightbbox(renderer)
        assert fig.bbox.contains(tight.x0, tight.y0) and fig.bbox.contains(tight.x1, tight.y1)
        boxes = sorted(
            [t.get_window_extent(renderer) for t in ax.get_xticklabels() if t.get_visible()],
            key=lambda b: b.x0,
        )
        assert all(a.x1 <= b.x0 for a, b in zip(boxes, boxes[1:])), (
            name,
            "overlapping x tick labels",
        )
        box = ax.get_window_extent(renderer)
        assert legendbox.y0 > box.y1
        for line in ax.lines:
            points = line.get_transform().transform(
                np.column_stack([line.get_xdata(), line.get_ydata()])
            )
            pad = line.get_markersize() / 2 * fig.dpi / 72
            assert np.all(points[:, 0] - pad > box.x0) and np.all(points[:, 0] + pad < box.x1)
            assert np.all(points[:, 1] - pad > box.y0) and np.all(points[:, 1] + pad < box.y1)
    for ext in os.environ.get("FIGURE_FORMATS", "pdf,png,svg").split(","):
        fig.savefig(ROOT / f"{name}.{ext}", dpi=220, bbox_inches=None, pad_inches=0)
    report = dict(
        name=name,
        source=SOURCE.name,
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        canvas_inches=[width, height],
        axes_bounds_inches=geometry,
        font_points=FONT,
        all_configured_rows_plotted=True,
        overlapping_x_tick_labels=False,
        all_markers_inside_axes=True,
        fixed_settings=FIXED,
        x_scale="log",
        major_B_ticks=MAJORS,
        minor_B_ticks=MINORS,
        checks=checks,
    )
    REPORTS.append(report)
    plt.close(fig)
    print(name, "verified", sum(x["points"] for x in checks), "points", flush=True)


def draw(source, output):
    global FIXED, SOURCE, ROOT
    SOURCE = Path(source)
    ROOT = Path(output)
    REPORTS.clear()
    setup()
    data = pd.read_csv(SOURCE, float_precision="round_trip")
    assert all(data[v].nunique() == 1 for v in ["epsilon", "delta", "k", "repetitions"])
    FIXED = {
        v: float(data[v].iloc[0]) if v in ["epsilon", "delta"] else int(data[v].iloc[0])
        for v in ["epsilon", "delta", "k", "repetitions"]
    }
    assert len(data) == len(BGRID) * len(METHODS) and not data.duplicated(["method", "B"]).any()
    assert set(data.method) == set(METHODS) and set(data.B) == set(BGRID)
    assert data.repetitions.nunique() == 1
    assert data.prop.between(0, 1).all() and (data.mse > 0).all()
    gap = 0.60
    width = 0.56 + 0.12 + 2 * W + gap
    height = 2.30
    fig, axes = plt.subplots(1, 2, figsize=(width, height))
    checks = []
    for c, metric in enumerate(["prop", "mse"]):
        ax = axes[c]
        ax.set_position([(0.56 + c * (W + gap)) / width, 0.48 / height, W / width, H / height])
        for method in METHODS:
            values = data[data.method.eq(method)].sort_values("B")
            checks.append(add_line(ax, values, metric, method))
        style(ax, metric)
        ax.set_ylabel(r"$\mathrm{Prop}_k$" if metric == "prop" else r"$\mathrm{MSE}_k$")
    finish(fig, "figure_B3", checks, ncol=2)

    (ROOT / "bound_validation.json").write_text(json.dumps(REPORTS, indent=2) + "\n")
