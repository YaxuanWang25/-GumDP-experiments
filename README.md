# GumDP experiments

Reproduction code for *Utility-Efficient Private Top-$k$ Selection under Gumbel Differential Privacy Guarantees* and the accompanying response letter.

The repository covers the paper's trade-off curves, privacy bounds, simulation and Wikipedia studies, plus the response letter's accounting example, bias–variance decomposition and budget allocation study. All inputs for the reported results are included. After installation, the experiments run offline on a CPU.

[Experiment index](#experiment-index) · [Data and calibration](#data-and-calibration)

## Reproduce all experiments

Run the commands from the repository root with Python 3.11. The tested environment is CPython 3.11.15, NumPy 2.4.4, pandas 3.0.2, SciPy 1.17.1 and Matplotlib 3.10.8.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py run
```

On Windows, use `py -3.11 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell. Run Python with assertions enabled.

The last command computes the theoretical curves, runs all 118,800 Monte Carlo repetitions and checks the privacy bounds and utility metrics. It generates **six manuscript figures and one response figure** in PDF, PNG and SVG, plus **three response tables** in CSV and Markdown. Open `runs/run/summary.json` to check the run status and find the seven PDFs. The [experiment index](#experiment-index) lists the figures and tables by number.

The scripts generate the scores for Figures 2 and R1 from their model parameters and seeds. The only bundled data array contains the [Wikipedia page counts](experiments/realdata/data/scores.npy) for Figures 3 and B.3. All three studies compute their noise scales, sample the ordered releases and generate their CSV files locally. The theoretical curves and privacy bounds are evaluated from formulas.

## Reproduction modes

| Command | What runs | Default output |
| --- | --- | --- |
| `python reproduce.py run` | Recompute the curves, repeat all three studies, verify the results and render all figures and tables | `runs/run/` |
| `python reproduce.py` | Perform the same full calculation and verification as `run` in a separate output directory | `runs/reproduce/` |
| `python reproduce.py verify` | Recompute and check all curves, privacy bounds, Monte Carlo results and Table R2 without rendering figures | `runs/verify/` |
| `python reproduce.py calibrate` | Recompute all 178 pairs of selection and release scales without Monte Carlo sampling | `runs/calibrate/` |

Each command creates a new directory. To repeat a command, supply a fresh path such as `python reproduce.py run --output runs/replication-2`. Each run records the software versions, study sizes and completion status in `summary.json`, with module logs under `logs/`. Full runs and verification runs write their numerical checks under `checks/`. A full run also checks the names and presence of all seven figures in each of the three formats.

### Generated data and reuse

The `run`, `reproduce` and `verify` modes write results under `data/simulation/`, `data/realdata/` and `data/allocation/` in the chosen output directory.

| File | Contents |
| --- | --- |
| `scores.npy` | The generated input scores for the simulation and budget allocation studies, one vector per study |
| `calibrations.csv` | Selection and release scales for each method and setting |
| `per_repetition.csv` | Recovery and ordered-score error for each repetition |
| `results.csv` | Mean recovery, mean squared error and repetition count for each setting |
| `traces/*.npz` | Ordered indices and released scores for 52 simulation, 104 Wikipedia and 22 budget allocation settings |
| `panel_results.csv`, `bound_results.csv` | Wikipedia results arranged for Figures 3 and B.3, respectively |

The `data/theory/` directory contains five CSV files covering Figures 1, B.1 and B.2 and the example in Q1.2b. It also contains the privacy budget calculations for Figure B.2(b) in `certificates.json`.

Table R2 reuses the simulation and Wikipedia releases. The script checks all 24 displayed values against a checksum of the rows in the response letter. See `tables/table_R2.md` for the formatted results and `tables/bias_variance.csv` for the estimates before scaling and rounding.

After a full run, the commands below redraw all figures and recompute Table R2 from the generated data without repeating the sampling.

```sh
python experiments/theory/run.py plot --data runs/run/data/theory --output runs/theory_plots
python experiments/simulation/run.py plot --input runs/run/data/simulation --output runs/simulation_plots
python experiments/realdata/run.py plot --input runs/run/data/realdata --output runs/realdata_plots
python experiments/allocation/run.py plot --input runs/run/data/allocation --output runs/allocation_plots
python experiments/bias_variance/run.py compute --input runs/run/data --output runs/table_R2
```

Keep local outputs under `runs/`. Git ignores this directory, trajectory archives and any `experiments/*/reference/` directories.

## Experiment index

Paths are relative to the run directory. The figure filenames match the manuscript and response letter. Figures 2 and 3 share a [single-row legend](experiments/plot_legend.py).

| Paper or response | Implementation | Output |
| --- | --- | --- |
| Figure 1 | [Directional trade-offs and their biconjugate envelope](experiments/theory/README.md) | `theory/figure_1` |
| Figure 2, Section 5.1 | [Simulated scores](experiments/simulation/README.md) | `simulation/figure_2` |
| Figure 3, Section 5.2 | [Wikipedia page views](experiments/realdata/README.md) | `realdata/figure_3` |
| Figures B.1 and B.2 | [Composition bounds and common monotonicity](experiments/theory/README.md) | `theory/figure_B1`, `theory/figure_B2` |
| Figure B.3 | [Per-user contribution bounds](experiments/realdata/README.md) | `realdata/figure_B3` |
| Q1.2b | [Joint and separate accounting](experiments/theory/lib/selection.py) | `data/theory/response_q12b.csv` |
| Tables R1 and R3 | [Mechanisms and allocation formulas](experiments/methods/run.py) | `tables/table_R1`, `tables/table_R3` |
| Table R2 | [Bias, variance and ordered-score error](experiments/bias_variance/README.md) | `tables/table_R2`, `tables/bias_variance.csv` |
| Figure R1 | [Privacy budget allocation](experiments/allocation/README.md) | `allocation/figure_R1` |

Tables R1 and R3 describe the methods. The export script formats their definitions. The underlying scale calculations are in the study modules. Table R2 uses the reference configurations of Figures 2 and 3. Its webpage columns are divided by 1,000 for display.

## Monte Carlo design

Each method releases an ordered sequence of indices and noisy scores. `prop` is the fraction of true top-$k$ indices recovered. `mse` compares each noisy score in release order with the nonprivate score of the same rank. Comparisons use the same total $(\varepsilon,\delta)$ budget for selection and release over all $k$ rounds.

| Experiment | Distinct method–setting pairs | Repetitions per pair | Outputs |
| --- | ---: | ---: | ---: |
| Simulation | 52 | 200 | 10,400 |
| Wikipedia, including contribution bounds | 104 | 1,000 | 104,000 |
| Budget allocation | 22 | 200 | 4,400 |
| **Total** | **178** | | **118,800** |

A setting shared by several panels is drawn once. Figure R1 has one JG-RNM run and seven budget splits for each two-stage baseline. The fixed input for Figure R1 differs from the one for Figure 2.

## Data and calibration

- The [simulation](experiments/simulation/config.json), [Wikipedia](experiments/realdata/design.json) and [budget allocation](experiments/allocation/config.json) configurations specify the grids and seeds. The [Wikipedia guide](experiments/realdata/README.md) explains optional reconstruction from six public hourly archives.
- The [synthetic score generator](experiments/synthetic_scores.py) uses separate random streams for score generation and mechanism noise. It checks the SHA-256 digest of each generated vector against the corresponding configuration. To allow for small differences between math libraries, it can also check a digest at nine decimal places. The experiments always use the full-precision scores.
- Verification recomputes the metrics from the generated trajectories, checks the CSV summaries and checks privacy accounting for all three studies. It also checks all 24 displayed values in Table R2 and the rankings and MSE ratios reported for Figure R1.
- [Shared privacy profiles](experiments/privacy.py) support the Appendix A.3 calibrations. JG-RNM uses the joint GumDP bound. TG-RNM splits the privacy budget for index selection and conditional release. Laplace-RNM and GG-RNM use their respective Laplace and Gaussian-DP bounds. The [simulation guide](experiments/simulation/README.md) details the numerical safeguards.
- Figures 1, B.1 and B.2 use the numerical grids in [parameters.json](experiments/theory/parameters.json). The [theory guide](experiments/theory/README.md) explains the curve identities, high-precision calculations and privacy checks. Text spacing may vary slightly across FreeType builds. Compare the CSV values when checking numerical agreement.
- The experiments use public or simulated data and fixed seeds for reproducibility. Do not reuse these public seeds for releases of confidential data.
