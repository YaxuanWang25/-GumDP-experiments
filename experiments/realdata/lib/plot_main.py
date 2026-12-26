"""Plot the three parameter sweeps in Figure 4 with B = 1."""

import hashlib
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, ScalarFormatter

STYLES = {
    "JG": ("JG-RNM", "#AD244B", "o", "-"),
    "TG": ("TG-RNM", "#705A92", "s", "-"),
    "Laplace": ("Laplace-RNM", "#238A8D", "^", "-"),
    "GG": ("GG-RNM", "#C88A25", "v", "-"),
}
WIDTH, HEIGHT = 372 / 72.27, 4.18
PANEL_W, PANEL_H, LEFT, RIGHT, BOTTOM, ROW_GAP = 1.25, 1.20, 0.56, 0.12, 0.48, 0.58
COL_GAP = (WIDTH - LEFT - RIGHT - 3 * PANEL_W) / 2
FONT = 8.0


def draw(source, output, design):
    SOURCE = Path(source)
    OUT = Path(output)
    DESIGN = {
        "designs": [
            {"id": design["design_id"], "anchor": design["anchor"], "sweeps": design["sweeps"]}
        ]
    }
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": FONT,
            "axes.labelsize": FONT,
            "axes.titlesize": FONT,
            "xtick.labelsize": FONT,
            "ytick.labelsize": FONT,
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
    all_data = pd.read_csv(SOURCE, float_precision="round_trip")
    all_data["method"] = all_data.method.replace(
        {label: key for key, (label, *_) in STYLES.items()}
    )
    assert set(all_data.design_id) == {cfg["id"] for cfg in DESIGN["designs"]}
    assert all_data.repetitions.nunique() == 1 and (all_data.B == 1).all()
    assert not all_data.duplicated(["design_id", "sweep", "method", "epsilon", "delta", "k"]).any()
    shared_limits = {}
    for param in ["epsilon", "delta", "k"]:
        part = all_data[all_data.sweep.eq(param)]
        lo = (
            max(0, float(np.floor((part.prop.min() - 0.005) / 0.01) * 0.01))
            if part.prop.min() > 0.9
            else max(0, float(np.floor((part.prop.min() - 0.03) / 0.05) * 0.05))
        )
        prop_upper = 1.01 if part.prop.min() > 0.9 else 1.04
        logs = np.log(part.mse)
        padding = 0.08 * (logs.max() - logs.min())
        shared_limits[param] = {
            "prop": [lo, prop_upper],
            "mse": [float(np.exp(logs.min() - padding)), float(np.exp(logs.max() + padding))],
        }
    prop_display = {
        "epsilon": ([0.8, 1.004], [0.8, 0.9, 1.0]),
        "delta": ([0.98, 1.002], [0.98, 0.99, 1.0]),
        "k": ([0.91, 1.003], [0.92, 0.94, 0.96, 0.98, 1.0]),
    }
    for param, (limits, ticks) in prop_display.items():
        part = all_data[all_data.sweep.eq(param)]
        assert limits[0] < part.prop.min() and limits[1] > part.prop.max()
        shared_limits[param]["prop"] = limits
    for cfg in DESIGN["designs"]:
        dataset = cfg["id"]
        anchor = cfg["anchor"]
        height = 3.95
        data = all_data[all_data.design_id.eq(dataset)].copy()
        assert not data.duplicated(["sweep", "method", "epsilon", "delta", "k"]).any()
        assert set(data.method) == set(STYLES)
        expected = set()
        for param, grid in cfg["sweeps"].items():
            for value in grid:
                point = anchor.copy()
                point[param] = value
                expected.add((point["epsilon"], point["delta"], point["k"]))
        actual = set(zip(data.epsilon, data.delta, data.k))
        assert actual == expected
        assert len(data) == len(STYLES) * sum(map(len, cfg["sweeps"].values()))
        assert (data.epsilon > 0).all() and (data.delta <= 0.1).all() and (data.k >= 10).all()
        assert np.isfinite(data[["prop", "mse"]]).all().all()
        assert data.prop.between(0, 1).all() and (data.mse > 0).all()
        fig, axs = plt.subplots(2, 3, figsize=(WIDTH, height))
        checks = []
        point_count = 0
        anchor_points = {m: [] for m in STYLES}
        for col, param in enumerate(["epsilon", "delta", "k"]):
            part = data[data.sweep.eq(param)]
            for fixed in ["epsilon", "delta", "k"]:
                if fixed != param:
                    assert (part[fixed] == anchor[fixed]).all()
            grid = cfg["sweeps"][param]
            part = part[part[param].isin(grid)]
            assert len(part) == len(grid) * len(STYLES)
            for method, (label, color, marker, ls) in STYLES.items():
                subset = part[part.method == method].sort_values(param)
                assert len(subset) == len(grid)
                at_anchor = subset[subset[param] == anchor[param]]
                if len(at_anchor):
                    assert len(at_anchor) == 1
                    anchor_points[method].append(
                        [float(at_anchor.iloc[0].prop), float(at_anchor.iloc[0].mse)]
                    )
                for row, metric in enumerate(["prop", "mse"]):
                    (line,) = axs[row, col].plot(
                        subset[param],
                        subset[metric],
                        color=color,
                        marker=marker,
                        ls=ls,
                        lw=1.0 if method == "JG" else 0.8,
                        ms=2.6,
                        label=label,
                        zorder=5 if method == "JG" else 3,
                    )
                    np.testing.assert_array_equal(line.get_xdata(), subset[param].to_numpy())
                    np.testing.assert_array_equal(line.get_ydata(), subset[metric].to_numpy())
                    checks.append(
                        dict(
                            panel=3 * row + col,
                            method=method,
                            points=len(subset),
                            exact_csv_values=True,
                        )
                    )
                    point_count += len(subset)
            for row in range(2):
                ax = axs[row, col]
                ax.set_position(
                    [
                        (LEFT + col * (PANEL_W + COL_GAP)) / WIDTH,
                        (BOTTOM + (1 - row) * (PANEL_H + ROW_GAP)) / height,
                        PANEL_W / WIDTH,
                        PANEL_H / height,
                    ]
                )
                ax.grid(axis="y", color="#E4E9EE", linewidth=0.8)
                ax.set_xlabel(
                    {"epsilon": r"$\varepsilon$", "delta": r"$\delta$", "k": r"$k$"}[param]
                )
                ticks = sorted(grid)
                ax.set_xticks(ticks)
                if param == "delta":
                    ax.set_xscale("log")
                    majors = (
                        ticks
                        if len(ticks) <= 5
                        else [x for x in ticks if int(round(np.log10(x))) % 2 != 0]
                    )
                    ax.set_xticks(majors)
                    ax.set_xticklabels([rf"$10^{{{int(round(np.log10(x)))}}}$" for x in majors])
                    ax.xaxis.set_minor_locator(FixedLocator([x for x in ticks if x not in majors]))
                    from matplotlib.ticker import NullFormatter

                    ax.xaxis.set_minor_formatter(NullFormatter())
                    ax.set_xlim(max(grid) * 1.45, min(grid) / 1.45)
                elif param == "epsilon":
                    ax.set_xscale("log")
                    majors = (
                        ticks
                        if len(ticks) <= 6
                        else [x for x in [0.05, 0.1, 0.2, 0.5, 1] if x in ticks]
                    )
                    ax.set_xticks(majors)
                    ax.set_xticklabels([f"{x:g}" for x in majors])
                    ax.xaxis.set_minor_locator(FixedLocator([x for x in ticks if x not in majors]))
                    from matplotlib.ticker import NullFormatter

                    ax.xaxis.set_minor_formatter(NullFormatter())
                    ax.set_xlim(min(grid) / 1.08, max(grid) * 1.08)
                else:
                    majors = [x for x in [15, 30, 50, 75] if x in ticks]
                    ax.set_xticks(majors)
                    ax.set_xticklabels([f"{x:g}" for x in majors])
                    ax.xaxis.set_minor_locator(FixedLocator([x for x in ticks if x not in majors]))
                    pad = 0.05 * (max(grid) - min(grid))
                    ax.set_xlim(min(grid) - pad, max(grid) + pad)
                if row == 0:
                    ax.set_ylim(shared_limits[param]["prop"])
                    ax.yaxis.set_major_locator(FixedLocator(prop_display[param][1]))
                    formatter = ScalarFormatter(useOffset=False)
                    formatter.set_scientific(False)
                    ax.yaxis.set_major_formatter(formatter)
                else:
                    ax.set_yscale("log")
                    ax.set_ylim(shared_limits[param]["mse"])
                ax.tick_params(
                    axis="both", which="major", labelsize=FONT, length=2.5, width=0.6, pad=2
                )
                ax.tick_params(axis="both", which="minor", length=1.4, width=0.45)
                ax.xaxis.labelpad = 3
                ax.yaxis.labelpad = 3
                for spine in ax.spines.values():
                    spine.set_linewidth(0.6)

        axs[0, 0].set_ylabel(r"$\mathrm{Prop}_k$")
        axs[1, 0].set_ylabel(r"$\mathrm{MSE}_k$")
        handles, labels = axs[0, 0].get_legend_handles_labels()
        legend = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1 - 0.025 / height),
            ncol=2,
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
        for ax in fig.axes:
            for text in ax.findobj(Text):
                text.set_fontsize(FONT)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        min_clearance = float("inf")
        for ax in fig.axes:
            assert not ax.get_title()
            labels = [t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
            boxes = sorted([t.get_window_extent(renderer) for t in labels], key=lambda b: b.x0)
            for prev, nxt in zip(boxes, boxes[1:]):
                assert prev.x1 + 0.3 < nxt.x0, (dataset, "overlapping x tick labels", prev, nxt)
            bounds = np.asarray(ax.get_position().bounds) * np.array([WIDTH, height, WIDTH, height])
            np.testing.assert_allclose(bounds[2:], [PANEL_W, PANEL_H], atol=1e-12, rtol=0)
            box = ax.get_window_extent(renderer)
            for line in ax.lines:
                points = ax.transData.transform(
                    np.column_stack([line.get_xdata(), line.get_ydata()])
                )
                gaps = np.concatenate(
                    [
                        points[:, 0] - box.x0,
                        box.x1 - points[:, 0],
                        points[:, 1] - box.y0,
                        box.y1 - points[:, 1],
                    ]
                )
                clearance = float(gaps.min() * 72 / fig.dpi - line.get_markersize() / 2)
                assert clearance > 0, (dataset, line.get_label(), clearance)
                min_clearance = min(min_clearance, clearance)
            text_box = ax.get_tightbbox(renderer)
            assert fig.bbox.contains(text_box.x0, text_box.y0) and fig.bbox.contains(
                text_box.x1, text_box.y1
            )
        for method, values in anchor_points.items():
            assert all(v == values[0] for v in values), (
                dataset,
                method,
                "inconsistent repeated anchor",
            )
        assert len(checks) == 6 * len(STYLES)
        assert point_count == 2 * len(STYLES) * sum(map(len, cfg["sweeps"].values()))
        stem = "figure_4"
        for ext in os.environ.get("FIGURE_FORMATS", "pdf,png,svg").split(","):
            fig.savefig(OUT / f"{stem}.{ext}", dpi=220, bbox_inches=None, pad_inches=0)
        report = dict(
            dataset=dataset,
            source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            anchor=anchor,
            shared_column_y_limits=shared_limits,
            repeated_anchor_values_identical=True,
            anchor_panel_occurrences={m: len(v) for m, v in anchor_points.items()},
            all_settings_plotted=True,
            line_count=len(checks),
            point_count=point_count,
            minimum_marker_clearance_points=min_clearance,
            dimensions_inches=[WIDTH, height],
            panel_dimensions_inches=[PANEL_W, PANEL_H],
            font_points=FONT,
            checks=checks,
            x_tick_labels_do_not_overlap=True,
        )
        (OUT / f"{stem}_validation.json").write_text(json.dumps(report, indent=2) + "\n")
        plt.close(fig)
        print(
            dataset,
            "plotted",
            point_count,
            "points; any repeated anchor values identical",
            flush=True,
        )
    (OUT / "axis_limits.json").write_text(json.dumps(shared_limits, indent=2) + "\n")
