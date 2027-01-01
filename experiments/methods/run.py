"""Export the definitions in response Tables R1 and R3 as Markdown and CSV."""

import argparse
import csv
from pathlib import Path

# These two tables describe the mechanisms. Table R2 is estimated from the scores.
R1 = [
    ("Method", "Reference", "Stage(s)", "Index selection", "Score release"),
    (
        "JG-RNM",
        "Ours",
        "1",
        "One set of Gumbel perturbations for both outputs",
        r"Joint $(\varepsilon,\delta)$-DP",
    ),
    (
        "TG-RNM",
        "Ours",
        "2",
        r"Gumbel noise, $(\varepsilon_{\mathrm{sel}},\delta^{\mathrm{EM}})$-DP",
        r"Centered Gumbel noise, $(\varepsilon_{\mathrm{rel}},\delta_k)$-DP",
    ),
    (
        "GG-RNM",
        "Kuang et al. (2026)",
        "2",
        r"Gumbel noise, $(\mu^\star/\sqrt{2})$-GDP",
        r"Gaussian noise, $(\mu^\star/\sqrt{2})$-GDP",
    ),
    (
        "Laplace-RNM",
        "Dwork et al. (2021)",
        "2",
        r"Laplace noise, $(\Delta_h/b^\star)$-DP",
        r"Laplace noise, $(\Delta_h/b^\star)$-DP",
    ),
]
R3 = [
    ("Method", "Index selection", "Score release"),
    (
        "TG-RNM",
        r"$(\varepsilon_{\mathrm{sel}}(\rho),\delta^{\mathrm{EM}})$-DP",
        r"$(\varepsilon-\varepsilon_{\mathrm{sel}}(\rho),\delta_k)$-DP",
    ),
    ("GG-RNM", r"$(\mu^\star\sqrt{\rho})$-GDP", r"$(\mu^\star\sqrt{1-\rho})$-GDP"),
    ("Laplace-RNM", r"$(2\rho\Delta_h/b^\star)$-DP", r"$(2(1-\rho)\Delta_h/b^\star)$-DP"),
]
PER_ROUND = (
    r"The per-round privacy budgets are $\mu^\star$-GDP for GG-RNM "
    r"and $(2\Delta_h/b^\star)$-DP for Laplace-RNM."
)
NOTES = {
    "R1": (
        f"{PER_ROUND} With the noise calibration in Appendix A.3, "
        r"all four methods satisfy $(\varepsilon,\delta)$-DP over $k$ rounds."
    ),
    "R3": (
        r"For TG-RNM, we set $\tau_1/\tau_2=(1-\rho)/\rho$ and use the privacy bound "
        r"in Theorem A.3 to optimize $\varepsilon_{\mathrm{sel}}(\rho)$ over all $k$ rounds. "
        + PER_ROUND
    ),
}


def export(output, name, rows):
    stem = output / f"table_{name}"
    with stem.with_suffix(".csv").open("x", newline="", encoding="utf-8") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)
    with stem.with_suffix(".md").open("x", encoding="utf-8") as stream:
        for row in [rows[0], ["---"] * len(rows[0]), *rows[1:]]:
            stream.write("| " + " | ".join(row) + " |\n")
        stream.write(f"\n{NOTES[name]}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    export(args.output, "R1", R1)
    export(args.output, "R3", R3)
