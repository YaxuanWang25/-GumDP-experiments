# Table R2 — bias, variance and score error

Table R2 in the response to Q2.1a uses the reference settings from Figures 3 and 4. Each method shares the same fixed scores within a study.

| Study | ε | δ | k | Repetitions per method |
| --- | ---: | ---: | ---: | ---: |
| Simulation | 0.3 | 10⁻⁵ | 25 | 200 |
| Wikipedia page views (B = 1) | 0.5 | 10⁻⁵ | 15 | 1,000 |

From the repository root, use one command to generate the samples and compute the table.

```sh
python experiments/bias_variance/run.py compute --output runs/table_R2
```

This command generates the simulated scores from the model and seed, loads the bundled Wikipedia counts, computes the noise scales and runs all four methods at each setting above. It writes the simulated scores to `runs/table_R2/data/simulation/scores.npy`. Each study also produces CSV files and four archives under its own `traces/` directory. Each archive contains all repetitions of one method at that setting.

If you have already run `python reproduce.py run`, reuse its samples without repeating the experiments. For the default or verification mode, replace `runs/run/data` with `runs/reproduce/data` or `runs/verify/data`, respectively.

```sh
python experiments/bias_variance/run.py compute --input runs/run/data --output runs/table_R2_reused
```

Alternatively, run the two studies separately at the Table R2 settings.

```sh
python experiments/simulation/run.py run --epsilon 0.3 --delta 1e-5 --k 25 --output runs/anchors/simulation
python experiments/realdata/run.py run --scope anchor --output runs/anchors/realdata
python experiments/bias_variance/run.py compute --input runs/anchors --output runs/table_R2_fresh
```

With `--input`, the script selects the rows above from each study's generated `results.csv` and loads their score arrays from `traces/`. The input must contain both `simulation/` and `realdata/` with their generated files. Omit `--input` to generate the samples automatically. Use a new output directory for each run.

## Calculation and checks

At each rank, subtract the corresponding ordered nonprivate score from every released score. Compute the square of the mean error, the population variance of the errors (denominator equal to the repetition count), and the mean squared error. Average each quantity over ranks. Total variance includes randomness from both selection and score release.

The script checks the per-repetition MSE, the reported mean MSE, and the identity **squared bias + variance = MSE** before rounding.

- `bias_variance.csv` contains unscaled estimates for all eight study–method combinations.
- `table_R2.csv` and `table_R2.md` display three decimal places after dividing the webpage entries by 1,000.
- `validation.json` records the checks and the SHA-256 digest of the four formatted rows.
- `expected.csv` is a local copy exported only after all 24 values match Table R2 at display precision. The script never reads it as an input.

For the published repetition counts, the script compares the computed digest with a fixed digest derived from the response letter. The digest covers the method names and six three-decimal values per row, in table order, with comma separators, UTF-8 encoding and a single LF after each row. The header is excluded. Reduced runs check the decomposition but skip the published-value comparison and `expected.csv` export.
