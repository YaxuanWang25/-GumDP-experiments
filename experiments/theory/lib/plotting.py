"""Plot existing CSV coordinates, retaining the current manuscript styling."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analytic import contacts


def read_csv(path):
    with path.open(newline="") as f:
        return [{key: float(v) for key, v in r.items()} for r in csv.DictReader(f)]


def _save(fig, output, name):
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(output / (name + "." + ext), dpi=240, bbox_inches=None)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.get_size_inches() * fig.dpi
    outside = []
    for ax in fig.axes:
        artists = [
            ax.xaxis.label,
            ax.yaxis.label,
            *ax.get_xticklabels(),
            *ax.get_yticklabels(),
            ax.title,
        ]
        if ax.get_legend():
            artists.append(ax.get_legend())
        for a in artists:
            if not a.get_visible():
                continue
            b = a.get_window_extent(renderer)
            if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > width + 0.5 or b.y1 > height + 0.5:
                outside.append(getattr(a, "get_text", lambda: "legend")())
    for a in fig.legends:
        b = a.get_window_extent(renderer)
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > width + 0.5 or b.y1 > height + 0.5:
            outside.append("figure legend")
    plt.close(fig)
    return dict(figure=name, clipped_artists=outside)


PANEL_W, PANEL_H = 1.25, 1.20
INK = "#213447"


def analytic(data, output, mu):
    rows = read_csv(data / "figure_1.csv")
    appendix_style()
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8A96A3",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "svg.fonttype": "none",
        }
    )
    # Keep the plotting area the same size as each experimental panel.
    width = 0.40 * 372 / 72.27
    height = 139 / 72
    bottom = 24 / 72
    fig = plt.figure(figsize=(width, height))
    left = (width - PANEL_W) / 2
    ax = fig.add_axes([left / width, bottom / height, PANEL_W / width, PANEL_H / height])
    ax.grid(axis="y", color="#E4E9EE", linewidth=0.8)
    ax.set_axisbelow(True)
    labels = [
        r"$T(\mathrm{Gum}(\mu,1),\mathrm{Gum}(0,1))$",
        r"$T(\mathrm{Gum}(0,1),\mathrm{Gum}(\mu,1))$",
        r"$B_\mu$",
    ]
    styles = [
        dict(color="#705A92", lw=0.8),
        dict(color="#238A8D", lw=0.8),
        dict(color="#AD244B", lw=1, ls="--"),
    ]
    for i, (label, style) in enumerate(zip(labels, styles)):
        r = [r for r in rows if int(r["curve"]) == i]
        alpha = np.array([v["alpha"] for v in r])
        beta = np.array([v["beta"] for v in r])
        ax.plot(alpha, beta, label=label, **style)
    a1, a2 = contacts(mu)
    for i, (x, y) in enumerate([(a1, a2), (a2, a1)], 1):
        ax.plot([x, x], [0, y], color="#667889", lw=0.6, ls=(0, (3, 2)), zorder=1.8)
        ax.plot(
            [x, x], [0, y], "o", color=INK, ms=3, mec="white", mew=0.4,
            clip_on=False, zorder=4,
        )
        ax.annotate(
            rf"$\alpha_{i}$", (x, 0), xytext=(-2, 4), textcoords="offset points",
            ha="right", va="bottom",
        )
    ax.set(xlabel="type I error", ylabel="type II error", xlim=(0, 1), ylim=(0, 1))
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    legend = fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center", bbox_to_anchor=(0.5, 1 - 0.025 / height),
        ncol=2, frameon=False,
        handlelength=1.6, handletextpad=0.35, columnspacing=0.9,
        labelspacing=0.35, borderaxespad=0, borderpad=0,
    )
    for line in legend.get_lines():
        line.set_linewidth(0.9)
    np.testing.assert_allclose(
        np.array(ax.get_position().size) * fig.get_size_inches(), [PANEL_W, PANEL_H],
        rtol=0, atol=1e-12,
    )
    return _save(fig, output, "figure_1")


def appendix_style():
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "mathtext.fontset": "dejavusans",
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "axes.labelpad": 3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": None,
            "path.simplify": False,
        }
    )


def composition(data, output):
    appendix_style()
    rows = read_csv(data / "figure_B1.csv")
    width, height = 2.05, 2.25
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0.56 / width, 0.43 / height, 1.25 / width, 1.2 / height])
    for key, color, ls, marker, label in [
        ("epsilon_corollary2", "#A7224D", "-", "o", "GumDP (Corollary 2)"),
        ("epsilon_generic", "#236D91", "--", "s", "Basic / advanced\ncomposition (Lemma A.2)"),
    ]:
        ax.plot(
            [r["k"] for r in rows],
            [r[key] for r in rows],
            color=color,
            ls=ls,
            marker=marker,
            ms=2.7,
            lw=1,
            label=label,
        )
    ax.set(xlabel=r"$k$", ylabel=r"$\varepsilon$", xlim=(0, 103), ylim=(0, 66))
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([0, 15, 30, 45, 60])
    ax.grid(axis="y", color="#DCE1E5", lw=0.45)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.51, 0.99),
        frameon=False,
        handlelength=1.8,
        labelspacing=0.3,
        handletextpad=0.4,
        borderaxespad=0,
    )
    return _save(fig, output, "figure_B1")


def monotonicity(data, output):
    appendix_style()
    aa = read_csv(data / "figure_B2a.csv")
    bb = read_csv(data / "figure_B2b.csv")
    width, height = 3.76, 2.27
    fig = plt.figure(figsize=(width, height))
    axes = [
        fig.add_axes([x / width, 0.53 / height, 1.25 / width, 1.2 / height]) for x in [0.56, 2.36]
    ]
    styles = [
        dict(color="#A7224D", ls="-", marker="o", lw=1, ms=2.7, label="With monotonicity"),
        dict(color="#236D91", ls="--", marker="s", lw=1, ms=2.7, label="Without monotonicity"),
    ]
    for key, style in zip(["delta_using_assumption", "delta_general"], styles):
        axes[0].plot([r["epsilon"] for r in aa], [r[key] for r in aa], **style)
    axes[0].set(
        xlabel=r"$\varepsilon$",
        ylabel=r"$\delta$",
        title="JG-RNM",
        yscale="log",
        ylim=(3e-11, 1.5e-2),
        xlim=(0.12, 1.03),
    )
    axes[0].set_xticks([0.2, 0.4, 0.6, 0.8, 1])
    axes[0].set_yticks([1e-2, 1e-4, 1e-6, 1e-8, 1e-10])
    for key, style in zip(["epsilon_using_assumption", "epsilon_general"], styles):
        axes[1].plot([r["k"] for r in bb], [r[key] for r in bb], **style)
    axes[1].set(
        xlabel=r"$k$", ylabel=r"$\varepsilon$", title="JG-RNM peeling", ylim=(0, 70), xlim=(-1, 102)
    )
    axes[1].set_xticks([1, 25, 50, 75, 100])
    axes[1].set_yticks([0, 20, 40, 60])
    for ax, letter in zip(axes, ["a", "b"]):
        ax.grid(axis="y", color="#DCE1E5", lw=0.45)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        fig.text(
            ax.get_position().x0 + 1.25 / width / 2,
            0.045 / height,
            "(" + letter + ")",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.51, 0.985),
        ncol=2,
        frameon=False,
        handlelength=1.6,
        columnspacing=0.8,
        handletextpad=0.4,
    )
    return _save(fig, output, "figure_B2")


def plot_all(data, output, mu):
    output.mkdir(parents=True, exist_ok=True)
    return [
        analytic(data, output, mu),
        composition(data, output),
        monotonicity(data, output),
    ]
