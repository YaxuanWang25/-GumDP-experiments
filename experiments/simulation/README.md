# Simulation · Figure 2

Run from the repository root with the environment in the [main guide](../../README.md). Use a new output path for each command. To reproduce Figure 2 in one step, run

```sh
python experiments/simulation/run.py plot --output runs/sim-figure
```

The script generates the scores and the parameter grid from [config.json](config.json), calibrates the noise scales and samples the releases. It writes the generated data to `runs/sim-figure/data/` and the figure as `figure_2.pdf`, `figure_2.png` and `figure_2.svg` to `runs/sim-figure/`. The file `plotted_data.csv` contains the panel coordinates.

To generate the data once and reuse them for verification and plotting, run

```sh
python experiments/simulation/run.py run --output runs/sim-data
python experiments/simulation/run.py verify --input runs/sim-data --privacy --output runs/sim-checks
python experiments/simulation/run.py plot --input runs/sim-data --output runs/sim-redrawn
```

## Generated files and checks

The full `run` command writes the following files in its output directory.

- `scores.npy` contains the 10,000 generated scores shared by all methods and settings.
- `calibrations.csv` records both noise scales and the privacy bound for each of 52 method and setting pairs.
- `results.csv` gives the mean recovery proportion, mean squared error and Monte Carlo standard errors for each pair.
- `per_repetition.csv` contains 10,400 rows, one per simulated output.
- `traces/` contains 52 compressed NumPy files with selected indices, released scores, true scores and per-repetition metrics.
- `config.json`, `environment.json` and `validation.json` document the run and its checks.

The `verify` command checks the grid, repetition counts and noise scales, recomputes the metrics from the trajectories and compares them with both result tables. Add `--privacy` to evaluate each privacy bound at the generated scales. The `replay` command also saves the verified trajectories and summaries. For example, the following commands verify a new simulation and replay its central setting.

```sh
python experiments/simulation/run.py verify --privacy --output runs/sim-verified
python experiments/simulation/run.py replay --input runs/sim-verified/data --epsilon 0.3 --delta 1e-5 --k 25 --output runs/sim-anchor
```

Without `--input`, each of `plot`, `verify` and `replay` first runs the simulation in a `data/` subdirectory of the chosen output path. With `--input`, these commands check the saved scores against the seeded model and reuse the supplied trajectories. For older runs without `scores.npy`, they regenerate the scores in memory and leave the input directory unchanged.

## Section 5.1

The fixed vector contains 10,000 scores. Background scores are $-\log U$ for uniform $U$ on $(0,1)$. At 20 signal positions the scores are $-\log\Phi(Z-5)$ for standard normal $Z$. The [generator](../synthetic_scores.py) draws the background first, samples the signal positions without replacement and replaces those entries. It checks the vector against the checksum in the configuration. The sensitivity is 0.01.

| Parameter | Values varied separately | Value held fixed in the other panels |
| --- | --- | --- |
| ε | 0.1, 0.2, 0.3, 0.4, 0.5 | 0.3 |
| δ | 10⁻³, 10⁻⁴, 10⁻⁵, 10⁻⁶ | 10⁻⁵ |
| k | 15, 20, 25, 30, 40, 50 | 25 |

Each of the four methods runs for 200 repetitions at each of 13 distinct settings. The central configuration supplies the simulation columns of [Table R2](../bias_variance/README.md).

The [configuration](config.json) records score seed 71003001, selection seed `671003001 + k` and release seed `671103001 + k`. The noise streams restart at each configuration, which pairs draws across settings when possible. To select a subset, use `--methods`, `--epsilon`, `--delta` or `--k`. For a short execution check, use `run --max-settings 1 --repetitions 3` with an output directory. Drawing the figure requires the full grid.

## Sampling

[The sampler](lib/experiment.py) generates the ordered indices for Gumbel selection by ranking a single perturbed vector. This has the same index distribution as successive Gumbel draws with removal. Conditional on those indices, JG-RNM draws each centered maximum at the log-sum-exp location of the remaining scores. This reproduces the joint output distribution. TG-RNM and GG-RNM add independent Gumbel and Gaussian noise to the selected item's true score. Laplace-RNM uses fresh Laplace perturbations each round and an independent release draw.

## Calibration for Figures 2, 3 and B.3

[Simulation calibration](lib/calibration.py) and [Wikipedia calibration](../realdata/lib/accounting.py) implement Appendix A.3 using [shared numerical profiles](../privacy.py). The target is $\delta'=\delta(1-10^{-5})$. Scalar inversions use a bracketing search and return the feasible endpoint at relative tolerance $10^{-8}$.

- **JG-RNM** inverts the $k$-round GumDP profile at the target budget.
- **TG-RNM** uses equal noise scales. For a trial scale, it minimizes the sum of the bounded-range selection bound and the GumDP score bound over the split of ε. It checks the endpoints and pure-composition breakpoint and refines candidate minima by bounded scalar search. The inner target carries a further relative margin of $10^{-6}$.
- **Laplace-RNM** uses $b=\Delta_h\sqrt{10k\log(1/\delta')}/\varepsilon$ for both stages in the parameter range of Appendix A.3.
- **GG-RNM** inverts the total GDP profile and allocates equal shares of the squared per-round GDP parameter to the two stages.

The numerical checks assess feasibility of the reported bounds. They do not establish a globally minimal noise variance. [Figure R1](../allocation/README.md) varies the allocation.

The default run computes the scales automatically. To compute them separately and reuse them, run

```sh
python experiments/simulation/run.py calibrate --output runs/sim-scales
python experiments/simulation/run.py run --calibrations runs/sim-scales/calibrations.csv --output runs/sim-recalibrated
```
