"""Draw both panels of response Figure R1."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, LogLocator


def plot(results, output, config):
    labels = config["methods"]
    colors = ["#AD244B", "#705A92", "#238A8D", "#C88A25"]
    markers = [None, "s", "^", "v"]
    rho = np.array(config["rho"])
    base = results[results.method == "JG-RNM"].iloc[0]
    n = int(base.repetitions)
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#243746",
            "xtick.color": "#243746",
            "ytick.color": "#243746",
            "axes.edgecolor": "#9DA9B4",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.65,
            "legend.fontsize": 8.8,
            "axes.axisbelow": True,
        }
    )
    w, h = 5.35, 2.12
    fig = plt.figure(figsize=(w, h), dpi=160)
    axes = []
    for j, metric in enumerate(("prop", "mse")):
        ax = fig.add_axes([(0.51 + j * 2.73) / w, 0.425 / h, 1.98 / w, 1.35 / h])
        axes.append(ax)
        ax.set_xlim(0.174, 0.826)
        ax.set_xticks(rho, [f"{x:.1f}" for x in rho])
        ax.set_xlabel(r"$\rho$", labelpad=2.7)
        if metric == "prop":
            ax.set_ylabel(r"$\mathrm{Prop}_k$", labelpad=3)
            ax.set_yticks(np.arange(0, 11, 2) / 10)
            ax.set_ylim(0, 1)
        else:
            ax.set_ylabel(r"$\mathrm{MSE}_k$", labelpad=3)
            ax.set_yscale("log")
            ax.set_ylim(min(0.5, results.mse.min() * 0.9), max(105, results.mse.max() * 1.1))
            ax.yaxis.set_major_locator(FixedLocator([1, 10, 100]))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.tick_params(axis="both", which="major", length=2.5, width=0.65, pad=2)
        ax.tick_params(axis="both", which="minor", length=1.5, width=0.4)
        ax.grid(axis="y", color="#E0E5E9", lw=0.75)
        ax.axhline(base[metric], color=colors[0], lw=1.12, label=labels[0], zorder=2)
        for i, label in enumerate(labels[1:], 1):
            data = results[results.method == label].sort_values("rho")
            np.testing.assert_array_equal(data.rho, rho)
            ax.plot(
                rho,
                data[metric].to_numpy(),
                color=colors[i],
                marker=markers[i],
                markersize=3.65,
                markeredgewidth=0,
                linewidth=1.03,
                label=label,
                zorder=4 if i == 1 else 3,
            )

    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.999),
        frameon=False,
        handlelength=1.75,
        handletextpad=0.36,
        columnspacing=1.04,
        borderaxespad=0.0,
    )
    fig.canvas.draw()
    metadata = {
        "Title": "Utility across privacy budget allocations (epsilon = 0.5, delta = 1e-5, k = 20)",
        "Subject": f"Mean top-k recovery and ordered-score MSE over {n} Monte Carlo repetitions",
    }
    fig.savefig(output / "figure_R1.pdf", metadata=metadata)
    fig.savefig(output / "figure_R1.png", dpi=300)
    fig.savefig(output / "figure_R1.svg")
    plt.close(fig)
