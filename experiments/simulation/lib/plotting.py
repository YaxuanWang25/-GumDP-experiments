"""Plot the six panels of Figure 3."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
from matplotlib.transforms import ScaledTranslation

ROOT = Path(__file__).resolve().parent
DESIGN = {}
DATA = None
STYLES = {
    "JG-RNM": ("#AD244B", "o"),
    "TG-RNM": ("#705A92", "s"),
    "Laplace-RNM": ("#238A8D", "^"),
    "GG-RNM": ("#C88A25", "v"),
}
TEXT_WIDTH = 372 / 72.27
PANEL_W, PANEL_H, FONT = 1.25, 1.20, 8.0
LEFT, RIGHT, BOTTOM, ROW_GAP = 0.56, 0.12, 0.48, 0.58
COL_GAP = (TEXT_WIDTH - LEFT - RIGHT - 3 * PANEL_W) / 2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
            "axes.edgecolor": "#8A96A3",
            "axes.labelcolor": "#213447",
            "text.color": "#213447",
            "xtick.color": "#213447",
            "ytick.color": "#213447",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def canvas(rows, columns, gap, height):
    width = LEFT + RIGHT + columns * PANEL_W + (columns - 1) * gap
    fig, axes = plt.subplots(rows, columns, figsize=(width, height), squeeze=False)
    for row in range(rows):
        for column in range(columns):
            axes[row, column].set_position(
                [
                    (LEFT + column * (PANEL_W + gap)) / width,
                    (BOTTOM + (rows - 1 - row) * (PANEL_H + ROW_GAP)) / height,
                    PANEL_W / width,
                    PANEL_H / height,
                ]
            )
    return fig, axes


def select(data, parameter, methods):
    part = data[data.method.isin(methods)]
    for fixed, value in DESIGN["anchor"].items():
        if fixed != parameter:
            part = part[part[fixed] == value]
    grid = DESIGN["sweeps"][parameter]
    part = part[part[parameter].isin(grid)]
    assert len(part) == len(methods) * len(grid)
    for method in methods:
        z = part[part.method == method]
        assert len(z) == len(grid) and set(z[parameter]) == set(grid)
    return part, grid


def limits(data):
    prop_lower = max(0.0, float(np.floor((data.prop.min() - 0.04) / 0.05) * 0.05))
    logs = np.log(data.mse)
    pad = 0.08 * (logs.max() - logs.min())
    return {
        "prop": [prop_lower, 1.04],
        "mse": [float(np.exp(logs.min() - pad)), float(np.exp(logs.max() + pad))],
    }


def line(ax, subset, parameter, metric, raw_method, panel, checks):
    base = label = raw_method
    color, marker = STYLES[base]
    ls = "-"
    (obj,) = ax.plot(
        subset[parameter],
        subset[metric],
        color=color,
        marker=marker,
        ls=ls,
        lw=1.0 if base == "JG-RNM" else 0.8,
        ms=2.6,
        label=label,
        zorder=5 if base == "JG-RNM" else 3,
    )
    np.testing.assert_array_equal(obj.get_xdata(), subset[parameter].to_numpy())
    np.testing.assert_array_equal(obj.get_ydata(), subset[metric].to_numpy())
    assert obj.get_linestyle() == ls
    checks.append(
        {
            "panel": panel,
            "parameter": parameter,
            "metric": metric,
            "method": raw_method,
            "legend_label": label,
            "linestyle": ls,
            "color": color,
            "marker": marker,
            "x": obj.get_xdata().tolist(),
            "y": obj.get_ydata().tolist(),
            "exact_csv_values": True,
        }
    )


def style(ax, parameter, metric, grid, ylimits):
    ax.set_xlabel({"epsilon": r"$\varepsilon$", "delta": r"$\delta$", "k": r"$k$"}[parameter])
    ticks = sorted(grid)
    if parameter == "delta":
        ax.set_xscale("log")
        ax.set_xticks(ticks, labels=[rf"$10^{{{int(round(np.log10(t)))}}}$" for t in ticks])
        ax.set_xlim(max(grid) * 1.45, min(grid) / 1.45)
    elif parameter == "epsilon":
        ax.set_xscale("log")
        ax.set_xticks(ticks, labels=[f"{t:g}" for t in ticks])
        ax.set_xlim(min(grid) / 1.08, max(grid) * 1.08)
        # Keep every numeric tick at 8 pt without changing the logarithmic axis.
        ax.get_xticklabels()[-1].set_horizontalalignment("left")
    else:
        ax.set_xticks(ticks, labels=[f"{t:g}" for t in ticks])
        pad = 0.05 * (max(grid) - min(grid))
        ax.set_xlim(min(grid) - pad, max(grid) + pad)
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(ylimits[metric])
    if metric == "mse":
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        step = 0.2 if ylimits["prop"][0] < 0.5 else 0.1
        ax.yaxis.set_major_locator(FixedLocator(np.arange(0, 1.001, step)))
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        ax.yaxis.set_major_formatter(formatter)
    ax.grid(axis="y", color="#E4E9EE", linewidth=0.8)
    ax.tick_params(axis="both", which="major", labelsize=FONT, length=2.5, width=0.6, pad=2)
    ax.tick_params(axis="both", which="minor", length=1.4, width=0.45)
    ax.xaxis.labelpad = 3
    ax.yaxis.labelpad = 3
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    if parameter == "epsilon":
        last = ax.get_xticklabels()[-1]
        last.set_transform(
            last.get_transform() + ScaledTranslation(-2.0 / 72, 0, ax.figure.dpi_scale_trans)
        )


def finish(fig, name, checks, rows, columns, legend_columns, extra):
    handles, labels = fig.axes[0].get_legend_handles_labels()
    width, height = fig.get_size_inches()
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.025 / height),
        ncol=legend_columns,
        frameon=False,
        fontsize=FONT,
        handlelength=1.6,
        handletextpad=0.35,
        columnspacing=0.9,
        labelspacing=0.35,
        borderaxespad=0.0,
    )
    for obj in legend.get_lines():
        obj.set_linewidth(0.9)
        obj.set_markersize(2.6)
    for ax in fig.axes:
        for text in ax.findobj(Text):
            text.set_fontsize(FONT)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    geometry = []
    min_clearance = float("inf")
    for ax in fig.axes:
        assert not ax.get_title()
        bounds = np.asarray(ax.get_position().bounds) * np.array([width, height, width, height])
        np.testing.assert_allclose(bounds[2:], [PANEL_W, PANEL_H], atol=1e-12, rtol=0)
        geometry.append(bounds.tolist())
        labels = [t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
        boxes = sorted([t.get_window_extent(renderer) for t in labels], key=lambda b: b.x0)
        assert all(a.x1 + 0.3 < b.x0 for a, b in zip(boxes, boxes[1:])), (
            name,
            ax.get_xlabel(),
            [t.get_text() for t in labels],
            "x tick overlap",
            [(a.x1, b.x0) for a, b in zip(boxes, boxes[1:])],
        )
        tight = ax.get_tightbbox(renderer)
        assert fig.bbox.contains(tight.x0, tight.y0) and fig.bbox.contains(tight.x1, tight.y1), (
            name,
            ax.get_ylabel(),
            tight.bounds,
            fig.bbox.bounds,
        )
        box = ax.get_window_extent(renderer)
        for obj in ax.lines:
            points = ax.transData.transform(np.column_stack([obj.get_xdata(), obj.get_ydata()]))
            clearances = np.concatenate(
                [
                    points[:, 0] - box.x0,
                    box.x1 - points[:, 0],
                    points[:, 1] - box.y0,
                    box.y1 - points[:, 1],
                ]
            )
            clearance = float(clearances.min() * 72 / fig.dpi - obj.get_markersize() / 2)
            assert clearance > 0, (name, obj.get_label(), clearance)
            min_clearance = min(min_clearance, clearance)
    legend_box = legend.get_window_extent(renderer)
    assert fig.bbox.contains(legend_box.x0, legend_box.y0) and fig.bbox.contains(
        legend_box.x1, legend_box.y1
    )
    assert all(legend_box.y0 > ax.get_tightbbox(renderer).y1 for ax in fig.axes)
    for extension in ("pdf", "png", "svg"):
        fig.savefig(ROOT / f"{name}.{extension}", dpi=260, bbox_inches=None, pad_inches=0)
    report = dict(
        name=name,
        rows=rows,
        columns=columns,
        source="results.csv",
        source_sha256=digest(DATA),
        display_design_sha256=digest(ROOT / "config.json"),
        canvas_inches=[width, height],
        axes_bounds_inches=geometry,
        panel_dimensions_inches=[PANEL_W, PANEL_H],
        font_points=FONT,
        methods_solid=True,
        metric_units={"prop": "proportion", "mse": "mean squared error"},
        x_tick_labels_do_not_overlap=True,
        no_text_or_markers_clipped=True,
        minimum_marker_clearance_points=min_clearance,
        all_user_requested_grid_points_plotted=True,
        line_count=len(checks),
        point_count=sum(len(x["x"]) for x in checks),
        checks=checks,
        **extra,
    )
    (ROOT / f"{name}_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    plt.close(fig)
    print(name, "verified", report["line_count"], "lines and", report["point_count"], "values")


def plot(input_folder, output_folder, config):
    global ROOT, DATA, DESIGN
    ROOT = Path(output_folder)
    DATA = Path(input_folder) / "results.csv"
    DESIGN = config
    setup()
    data = pd.read_csv(DATA, float_precision="round_trip")
    assert not data.duplicated(["method", "epsilon", "delta", "k"]).any()
    assert (data.repetitions == DESIGN["repetitions"]).all()
    assert data.prop.between(0, 1).all() and (data.mse > 0).all()
    fig, axes = canvas(2, 3, COL_GAP, 3.95)
    methods = DESIGN["methods"]
    checks, anchors, plotted = [], {}, []
    for column, parameter in enumerate(("epsilon", "delta", "k")):
        part, grid = select(data, parameter, methods)
        ylimits = limits(part)
        for method in methods:
            z = part[part.method == method].sort_values(parameter)
            at_anchor = z[z[parameter] == DESIGN["anchor"][parameter]].iloc[0]
            anchors.setdefault(method, []).append([float(at_anchor.prop), float(at_anchor.mse)])
            plotted.extend(
                dict(row, figure="figure_3", sweep=parameter) for row in z.to_dict("records")
            )
            for row, metric in enumerate(("prop", "mse")):
                line(axes[row, column], z, parameter, metric, method, 3 * row + column, checks)
        for row, metric in enumerate(("prop", "mse")):
            style(axes[row, column], parameter, metric, grid, ylimits)
    for method, values in anchors.items():
        assert values[0] == values[1] == values[2], (method, "anchor differs across panels")
    axes[0, 0].set_ylabel(r"$\mathrm{Prop}_k$")
    axes[1, 0].set_ylabel(r"$\mathrm{MSE}_k$")
    finish(
        fig,
        "figure_3",
        checks,
        2,
        3,
        2,
        {
            "anchor": DESIGN["anchor"],
            "sweeps": DESIGN["sweeps"],
            "anchors_identical_across_panels": True,
        },
    )

    plotted = pd.DataFrame(plotted)
    plotted.to_csv(ROOT / "plotted_data.csv", index=False)
    publication = plotted.drop(columns=["figure", "sweep"]).drop_duplicates(
        ["method", "epsilon", "delta", "k"]
    )
    assert len(publication) == len(methods) * (
        1 + sum(len(grid) - 1 for grid in DESIGN["sweeps"].values())
    )
    publication.to_csv(ROOT / "publication_results.csv", index=False)
