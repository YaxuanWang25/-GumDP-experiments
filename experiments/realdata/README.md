# Wikipedia page views · Figures 4 and B.3

The bundled [score vector](data/scores.npy) contains 108,875 aggregate webpage counts. All reported settings use this same vector, including the webpage columns of [Table R2](../bias_variance/README.md). No raw downloads are needed to run the experiments.

## Run from the repository root

Install the dependencies in the [main guide](../../README.md). Use a new output directory for each command. To generate, check and plot the full study, run

```sh
python experiments/realdata/run.py run --output runs/wiki-data
python experiments/realdata/run.py verify --input runs/wiki-data --privacy --output runs/wiki-checks
python experiments/realdata/run.py plot --input runs/wiki-data --output runs/wiki-figures
```

The `run` command computes the noise scales from [design.json](design.json) and samples all four methods at 26 settings using the bundled scores and fixed seeds. It creates all result files locally under `runs/wiki-data/`.

| Generated file | Contents |
| --- | --- |
| `calibrations.csv` | Noise scales and privacy bounds for each method and setting |
| `results.csv` | Mean recovery and mean squared error, seeds and paths to the archives |
| `per_repetition.csv` | Recovery and mean squared error for each repetition |
| `panel_results.csv` and `bound_results.csv` | Data for Figures 4 and B.3, respectively |
| `traces/*.npz` | 104 archives of ordered indices, scores and metrics, each with 1,000 repetitions |
| `run_info.json` | Run settings and elapsed time |

The `verify` and `replay` commands recompute the metrics from the sampled trajectories and check the per-repetition values, means, figure data and calibration records. Pass `--privacy` to `verify` to recompute the privacy bounds. The `plot` command draws `figure_4.pdf` and `figure_B3.pdf` from the generated figure data. Use the default 1,000 repetitions for plotting. Short runs can produce estimates outside the fixed axis limits of the published figures.

With `--input`, these commands read an existing full run and report missing inputs. Without `--input`, each first generates a full run under `OUTPUT/data/`. For example, the following command generates the data under `runs/wiki-fresh/data/` and saves the figures in `runs/wiki-fresh/`.

```sh
python experiments/realdata/run.py plot --output runs/wiki-fresh
```

To sample just the four webpage archives used in [Table R2](../bias_variance/README.md), run

```sh
python experiments/realdata/run.py run --scope anchor --output runs/wiki-anchor
```

To recompute the scales independently, follow the [calibration notes](../simulation/README.md#calibration-for-figures-3-4-and-b3) and run

```sh
python experiments/realdata/run.py calibrate --output runs/wiki-scales
python experiments/realdata/run.py run --calibrations runs/wiki-scales/calibrations.csv --output runs/wiki-recalibrated
```

## Section 5.2 and Appendix B.3

| Parameter | Grid | Reference value |
| --- | --- | --- |
| ε | 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.3, 0.4, 0.5 | 0.5 |
| δ | 10⁻³, 10⁻⁴, 10⁻⁵, 10⁻⁶, 10⁻⁷ | 10⁻⁵ |
| k | 15, 20, 25, 30, 40, 50, 75 | 15 |
| B | 1, 2, 5, 10, 15, 20, 30, 50 | 1 |

Figure 4 varies ε, δ and k separately at B = 1. Figure B.3 varies B alone. The aggregate archive cannot identify individual contributions. We assume that a user contributes at most B views to any one page over the six hours, so that sensitivity is B under addition or removal of a user. Each method is recalibrated when B changes.

[The design](design.json) contains 26 unique configurations, with 1,000 repetitions for each method. Selection, release and identity seeds are `2026121901 + k`, `2026121902 + k` and `2026121903 + k`. The sampler uses batches of 100. [The grouped algorithm](lib/grouped_engine.py) samples the maximum perturbation for each distinct score. For a group of size $m$ with noise CDF $F$, this maximum has CDF $F^m$. It then chooses a remaining member of the winning group uniformly. The oracle ranking resolves ties in input order.

## Optional reconstruction from Wikimedia

The [raw manifest](preprocessing/raw_manifest.json) lists the six public [Wikimedia pagecounts-raw archives](https://dumps.wikimedia.org/other/pagecounts-raw/2007/2007-12/) for December 9, 2007, from 18 through 23 UTC inclusive. It contains the precise filenames, source URLs and SHA-256 checksums. Place the six compressed files in `raw/`, keeping their original filenames. The 22 UTC filename ends in `220001.gz`.

```sh
python experiments/realdata/preprocessing/build_scores.py --raw-dir raw --output runs/wiki-scores.npy
```

[The preprocessing script](preprocessing/build_scores.py) checks each archive and sums positive English Wikipedia counts by page in first-seen order. It drops external URLs, common image and static file extensions, and pages with fewer than 50 total views. It saves the counts as a little-endian float64 NumPy vector and checks its hash against the bundled input. Page names and individual records are absent from the score vector.
