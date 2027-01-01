# Trade-off curves and privacy bounds

Install the dependencies in the [main guide](../../README.md) and run the following command from the repository root. Each command needs a new output path.

```sh
python experiments/theory/run.py plot --output runs/theory-plots
```

The script evaluates the formulas using [parameters.json](parameters.json), saves five CSV files and `certificates.json` under `runs/theory-plots/data/`, and renders Figures 1, B.1 and B.2 in PDF, SVG and PNG.

To compute the data once, verify the results and reuse them for plotting, run

```sh
python experiments/theory/run.py compute --output runs/theory-data
python experiments/theory/run.py verify --data runs/theory-data --output runs/theory-check.json
python experiments/theory/run.py plot --data runs/theory-data --output runs/theory-recomputed
```

After `python reproduce.py run`, use `--data runs/run/data/theory` to reuse the full run. The privacy comparison for Q1.2b is in `runs/run/data/theory/response_q12b.csv`. With no `--data`, `verify` performs the calculations in a temporary directory and keeps only the JSON report.

| Location | Data file | Calculation |
| --- | --- | --- |
| Figure 1 | `figure_1.csv` | Two directional Gumbel trade-offs and their convex envelope for μ = 1 |
| Figure B.1 | `figure_B1.csv` | GumDP versus basic and advanced composition |
| Figure B.2 | `figure_B2a.csv`, `figure_B2b.csv` | Single-round and peeling bounds with and without common monotonicity |
| Response Q1.2b | `response_q12b.csv` | Separate and joint privacy accounting under common monotonicity |

Figure B.2 combines both panels in `figure_B2.pdf` and the corresponding SVG and PNG files. The file `certificates.json` records the privacy budget allocations for Figure B.2(b).

## Interpreting the comparisons

The appendix and response examples use noise scale 0.2 and sensitivity 0.01, so μ = 0.05. The target δ for the ε comparisons is 10⁻⁵. All grids appear in [parameters.json](parameters.json).

In Q1.2b, separate accounting uses a μ-bounded-range selection guarantee and the GumDP composition bound for score release. The code optimizes the split of δ between these two guarantees. At one and ten rounds, respectively, the resulting ε values are 0.435 and 1.205. Joint accounting gives 0.385 and 0.816. Figure B.2(b) compares the same joint bound with a different guarantee that drops common monotonicity, uses a 2μ selection range and applies basic or advanced composition to the scores. This explains the distinct ten-round value of 5.841 in that figure.

## Numerical checks

Figure 1 uses 3,003 coordinates across three curves, with the type I error running from 0 to 1 in increments of 0.001. The checks cover the grid, the range of the trade-off functions, monotonicity, convexity, the two directional formulas and the envelope bound. The code checks inverse symmetry using the chi-square formula for a single round and compares the intercept of the central segment with $1-\delta(0)$ using an independent evaluation of the privacy profile. The absolute tolerance is 10⁻¹².

For Figure B.1, verification checks the basic and advanced bounds by allocating δ directly, with relative tolerance 10⁻⁸. It also checks that the gap between the two composition bounds widens on the reported grid. The Gumbel profiles in Figures B.1 and B.2(a) are checked using 80-digit decimal arithmetic with relative tolerance 10⁻⁹.

For Figure B.2(b), the code checks the privacy allocations against the target δ and compares the joint bound with Figure B.1. The two examples in Q1.2b are checked against the four reported ε values at three decimal places. These numerical searches yield sufficient bounds and do not establish global optimality.
