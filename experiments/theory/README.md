# Trade-off curves and privacy bounds

Install the dependencies in the [main guide](../../README.md) and run the following command from the repository root. Each command needs a new output path.

```sh
python experiments/theory/run.py plot --output runs/theory-plots
```

The script evaluates the formulas using [parameters.json](parameters.json), saves seven CSV files and `certificates.json` under `runs/theory-plots/data/`, and renders the five figures in PDF, SVG and PNG. It also places a copy of `response_q12b.csv` alongside the figures.

To compute the data once, check them and reuse them for plotting, run

```sh
python experiments/theory/run.py compute --output runs/theory-data
python experiments/theory/run.py verify --data runs/theory-data --output runs/theory-check.json
python experiments/theory/run.py plot --data runs/theory-data --output runs/theory-recomputed
```

After `python reproduce.py run`, use `--data runs/run/data/theory` to reuse the full run. With no `--data`, `verify` performs the calculations in a temporary directory and keeps only the JSON report.

| Location | Output stem | Calculation |
| --- | --- | --- |
| Figure 1(a) | `figure_1a` | Two directional Gumbel trade-offs and their convex envelope for μ = 1 |
| Figure 1(b) | `figure_1b` | Single-release bound for μ = 0.5, 1, 1.5, 2 |
| Figure 2 | `figure_2` | Ten-fold composition for μ = 0.2, 0.4, 0.6, 0.8, 1 |
| Figure B.1 | `figure_B1` | GumDP versus basic and advanced composition |
| Figure B.2 | `figure_B2a`, `figure_B2b` | Single-round and peeling bounds with and without common monotonicity |
| Response Q1.2b | `response_q12b.csv` | Separate and joint privacy accounting under common monotonicity |

Figure B.2 combines the two panels in one plot. The file `certificates.json` records the privacy budget allocations for Figure B.2(b).

## Interpreting the comparisons

The appendix and response examples use noise scale 0.2 and sensitivity 0.01, so μ = 0.05. The target δ for the ε comparisons is 10⁻⁵. All grids appear in [parameters.json](parameters.json).

In Q1.2b, separate accounting uses a μ-bounded-range selection guarantee and the GumDP composition bound for score release. The code optimizes the split of δ between these two guarantees. At one and ten rounds, respectively, the resulting ε values are 0.435 and 1.205. Joint accounting gives 0.385 and 0.816. Figure B.2(b) compares the same joint bound with a different guarantee that drops common monotonicity, uses a 2μ selection range and applies basic or advanced composition to the scores. This explains the distinct ten-round value of 5.841 in that figure.

## Numerical checks

Figures 1 and 2 use 14,008 coordinates calculated at increments of 0.001 in the type I error. The checks cover the grid, the range of the trade-off functions, monotonicity, convexity, the two directional curves and the diagonal baseline. For each symmetric envelope, the code checks inverse symmetry and compares the intercept of its central linear segment with $1-\delta(0)$ using an independent evaluation of the privacy profile. The absolute tolerance is 10⁻¹².

For Figure B.1, verification checks the basic and advanced bounds by allocating δ directly, with relative tolerance 10⁻⁸. It also checks that the gap between the two composition bounds widens on the reported grid. The Gumbel profiles in Figures B.1 and B.2(a) are checked using 80-digit decimal arithmetic with relative tolerance 10⁻⁹.

For Figure B.2(b), the code checks the privacy allocations against the target δ and compares the joint bound with Figure B.1. The two examples in Q1.2b are checked against the four reported ε values at three decimal places. These numerical searches yield sufficient bounds and do not establish global optimality.
