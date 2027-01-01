# Budget allocation in Figure R1

This experiment follows the allocation rules in Table R3 of the response letter. It compares index recovery and score error while the three two-stage baselines shift their privacy budgets between selection and release.

## Reproduce the figure

Install the dependencies in the [main guide](../../README.md) and run the following command from the repository root. Use a new or empty output directory for each command.

```sh
python experiments/allocation/run.py plot --output runs/r1-figure
```

The script generates a fixed vector of scores and calibrates the noise scales from [config.json](config.json). It samples all 22 settings and checks the results. It writes the data under `runs/r1-figure/data/` and saves `figure_R1.pdf`, `figure_R1.png` and `figure_R1.svg` in `runs/r1-figure/`.

Matplotlib 3.10.8 with FreeType 2.14.3 reproduces the label placement in the response letter. Other FreeType versions can shift the text and legend slightly. The numerical values in `results.csv` are independent of the renderer.

To generate the samples once and reuse them for verification and plotting, run

```sh
python experiments/allocation/run.py run --output runs/r1-samples
python experiments/allocation/run.py verify --input runs/r1-samples --privacy --output runs/r1-check
python experiments/allocation/run.py plot --input runs/r1-samples --output runs/r1-redrawn
```

Both `plot` and `verify` generate a full study under `OUTPUT/data/` when you omit `--input`. With `--input`, they check the saved scores against the seeded model and reuse the supplied trajectories. For older runs without `scores.npy`, they regenerate the scores in memory. After `python reproduce.py run`, use `--input runs/run/data/allocation` to reuse its samples.

To recompute and use the noise scales in a separate run, use

```sh
python experiments/allocation/run.py calibrate --output runs/r1-scales
python experiments/allocation/run.py run --calibrations runs/r1-scales/calibrations.csv --output runs/r1-recalibrated
```

For a quick execution check, add `--repetitions 3` to a `run` command. Use the default 200 repetitions to reproduce Figure R1.

## Design

- The [generator](../synthetic_scores.py) uses the two-component model with 10,000 items, 15 signals and shift 4. It checks the scores against the checksum in the configuration. All methods use this vector and sensitivity 0.01. Figure R1 has its own settings, distinct from manuscript Figure 2.
- All methods release 20 index-score pairs with a total privacy budget of $\varepsilon=0.5$ and $\delta=10^{-5}$. The seven selection weights $\rho$ are 0.2 through 0.8 in increments of 0.1.
- Each of the 22 configurations uses 200 Monte Carlo repetitions. The score, selection and release seeds are 71003001, 2026510302 and 2026510431. The code restarts the two noise streams for each configuration so methods share random numbers where applicable.
- `prop` measures the fraction of the true top 20 indices recovered. `mse` compares each released score in peeling order to the true score of the corresponding rank. The released scores stay in their original order.

| Method | Allocation rule |
|---|---|
| JG-RNM | A joint release has no stage split. Its row has an empty `rho` field and supplies both horizontal reference lines. |
| TG-RNM | Fix the selection-to-release scale ratio at $(1-\rho)/\rho$ and optimize the privacy-bound split over all 20 rounds. |
| Laplace-RNM | Use scales $b^*/(2\rho)$ and $b^*/(2(1-\rho))$, preserving the per-round privacy budget. |
| GG-RNM | Allocate fractions $\rho$ and $1-\rho$ of the squared per-round GDP parameter to selection and release. |

The implementation in [lib/calibration.py](lib/calibration.py) uses [the shared privacy profiles](../privacy.py). The TG-RNM optimization uses public parameters only. No empirical utility measurements enter the scale calculation.

For JG-RNM, `lib/experiment.py` samples the ordered indices with the Gumbel top-k identity. Conditional on those indices, it samples each centered noisy maximum using the log-sum-exp of the scores still available in that round. This reproduces the joint output law of JG-RNM peeling.

## Generated files and checks

| File | Contents for the full study |
| --- | --- |
| `scores.npy` | The generated scores shared by all 22 settings |
| `calibrations.csv` | Selection and release scales and certified privacy bounds for 22 settings |
| `traces/*.npz` | 22 archives containing ordered indices, released scores and both utility metrics |
| `per_repetition.csv` | 4,400 pairs of recovery proportions and mean squared errors |
| `results.csv` | The 22 mean metric pairs plotted in Figure R1 |

The `run`, `verify` and `plot` commands recompute both metrics from each ordered release, check the individual values and means against the generated tables, and write `validation.json` in the command's output directory. The `verify --privacy` command also recalculates the scales and privacy bounds.

For 200 repetitions, the checks cover the conclusions in Q2.4b. JG-RNM has the lowest mean squared error at every allocation. Only TG-RNM at $\rho=0.7$ and $0.8$ has higher mean recovery. The corresponding ratios of TG-RNM to JG-RNM mean squared error round to 2.21 and 3.70, respectively. Reduced runs skip these checks.
