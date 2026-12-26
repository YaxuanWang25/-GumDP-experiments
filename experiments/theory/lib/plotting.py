"""Plot existing CSV coordinates, retaining the current manuscript styling."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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


def analytic(data, output, name):
    rows = read_csv(data / (name + ".csv"))
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update(
        {"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42, "path.simplify": False}
    )
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    if name == "figure_1a":
        labels = [
            r"$T(\mathrm{Gum}(\mu,1),\mathrm{Gum}(0,1))$",
            r"$T(\mathrm{Gum}(0,1),\mathrm{Gum}(\mu,1))$",
            r"$B_\mu$",
        ]
        styles = [
            dict(color="red", alpha=0.8, lw=2),
            dict(color="blue", alpha=0.8, lw=2),
            dict(color="black", ls="--", lw=2),
        ]
    else:
        mus = [0.5, 1, 1.5, 2] if name == "figure_1b" else [0.2, 0.4, 0.6, 0.8, 1]
        labels = [
            rf"$B_{{{m:g}}}$" if name == "figure_1b" else rf"$B_{{{m:g}}}^{{10}}$" for m in mus
        ] + [None]
        styles = [dict(lw=1.5) for _ in mus] + [dict(color="black", ls="--", lw=1.5)]
    for i, (label, style) in enumerate(zip(labels, styles)):
        r = [r for r in rows if int(r["curve"]) == i]
        ax.plot([x["alpha"] for x in r], [x["beta"] for x in r], label=label, **style)
    if name == "figure_1a":
        a1 = np.exp(1 / np.expm1(-1))
        a2 = -np.expm1(np.exp(-1) / np.expm1(-1))
        ax.plot([a1, a2], [a2, a1], "k.", ms=5)
    ax.set(xlabel="type I error", ylabel="type II error", xlim=(0, 1), ylim=(0, 1))
    ax.set_aspect("equal")
    ax.legend(loc="upper right", frameon=True)
    return _save(fig, output, name)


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
        dict(color="#A7224D", ls="-", marker="o", lw=1, ms=2.7, label="Using Assumption 1"),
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


def plot_all(data, output):
    output.mkdir(parents=True, exist_ok=True)
    return [analytic(data, output, n) for n in ["figure_1a", "figure_1b", "figure_2"]] + [
        composition(data, output),
        monotonicity(data, output),
    ]
