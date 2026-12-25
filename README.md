# Short-Term Load Forecasting Benchmark

[![Tests](https://github.com/DR-ZohrehKaheh/load-forecasting-benchmark/actions/workflows/tests.yml/badge.svg)](.github/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23335492.svg)](https://doi.org/10.5281/zenodo.23335492)

This Python benchmark compares nine ways to forecast hourly electricity demand for one balancing authority. All predictors use the same target timestamps and can use observations only from before the target hour. The comparison asks whether tree ensembles or sequence models improve on persistence and daily or weekly seasonal forecasts.

Lei Xing wrote the original undergraduate project under Dr Zohreh Kaheh’s supervision. Dr Kaheh taught the methods and contributed to software development and validation. See [contributions](AUTHORS.md) and [methods](docs/METHODS.md) for the scope of this revised benchmark.

[Run the synthetic demo](#quick-start-without-research-data) · [Use EIA data](#run-with-locally-held-eia-files) · [Validation record](docs/VALIDATION.md) · [Citation](#attribution-and-citation)

## From peak demand to hourly forecasts

At Niroo Research Institute, Dr Kaheh worked on peak-load forecasting and demand drivers for Tehran’s distribution network. Here the task is different. Given the observations available before each target hour, how much does a more complex model improve on last week’s load at the same hour?

The [earlier energy projects](https://dr-zohrehkaheh.github.io/research.html#peak-load) provide professional context. Lei Xing and Zohreh Kaheh’s [related paper](https://doi.org/10.1049/aie2.70011) studies fair benchmarking. The comparison below uses this repository’s synthetic data and settings. The historical check uses PJM data. Neither uses Tehran data or reproduces the article’s reported estimates.

## Synthetic comparison

![First 72 test hours of artificial demand with a tree ensemble and weekly baseline](docs/load-comparison.svg)

For this demonstration, all nine predictors shared 576 synthetic test hours. The chart shows the first 72. Mean absolute error over the full synthetic test split was 7.94 MW for the tree ensemble, 9.41 MW for the weekly baseline and 21.48 MW for persistence. The synthetic pattern favours methods that exploit seasonality. This comparison cannot determine which model will perform best on a real grid.

Reproduce this figure’s inputs with `python -m load_forecasting.run --demo --seed 42 --epochs 2 --trees 100 --output-dir outputs/preview`. Use the test rows in `metrics.csv` and the series in `test_predictions.csv`. Two epochs are sufficient for an execution example only.

The [separate PJM verification](docs/VALIDATION.md) evaluated the same nine predictors on 4,224 common test hours. The [related article](https://doi.org/10.1049/aie2.70011) has its own experimental design.

## Models and evaluation

| Model | Input representation |
| --- | --- |
| Persistence | Last observed demand |
| Daily and weekly seasonal baselines | Demand 24 and 168 hours earlier |
| Random Forest and LightGBM | Lagged demand, past-only rolling summaries and calendar features |
| Equal-weight ensemble | Mean of Random Forest and LightGBM predictions |
| LSTM with 24-hour and 168-hour histories | Ordered demand sequences; identical network architecture, different lookback |
| Transformer with 24-hour history | Ordered demand sequence with positional encoding |

All models are evaluated on a common set of targets with a complete preceding week. Default real-data partitions are training before 1 January 2023, validation from 1 January to 30 June 2023, and testing from 1 July 2023 onward. The [data guide](data/README.md) describes the six 2021–2023 files used for this split. Run metadata record the files, split dates and package versions.

MAE and RMSE are reported in the input demand unit, MW, alongside R². Neural early stopping uses validation loss; test results do not select epochs or model settings. Tree hyperparameters and ensemble weights are fixed. The models use different representations, so this is a comparison of complete forecasting pipelines, not a claim about intrinsic architectural superiority.

## Quick start without research data

Use Python 3.12 in a fresh virtual environment. Run commands from the repository root:

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m load_forecasting.run --demo --epochs 2 --trees 20 --output-dir outputs/demo
```

The demo generates artificial demand locally, trains every included model, and writes a labelled synthetic plot. Two epochs demonstrate execution only; they do not establish model quality.

## Run with locally held EIA files

Place the six half-year electricity CSV files in `data/raw/`, following [the data guide](data/README.md). Files remain local and are ignored by Git. Select one balancing authority explicitly:

```bash
python -m load_forecasting.run --data-dir data/raw --authority PJM --validation-start 2023-01-01 --test-start 2023-07-01 --epochs 20 --trees 100 --output-dir outputs/pjm
```

The local verification used PJM. The original study may have used a different authority or aggregation. The upper demand bound defaults to 1,000,000 MW and is configurable with `--max-demand-mw`. Review its suitability before using another series. No percentile threshold is inferred from the test data.

Each run requires a new output directory and produces:

- `metrics.csv`: validation and test scores for all nine predictors.
- `validation_predictions.csv` and `test_predictions.csv`: aligned observations and predictions.
- `run_metadata.json`: data audit, splits, transformations, configuration, versions and input hashes.
- `training_history.json`: training and validation loss by neural epoch.
- `synthetic_forecast.png`: generated only for the artificial demo.

These outputs stay local. The repository does not include numerical results from the supplied research files.

## Scope of the published version and data handling

- Legacy EIA exports contain several authorities. They are never concatenated into a single load trajectory or implicitly summed.
- Only dates containing exactly hours 1–24 for the selected authority are accepted. A 23-hour or 25-hour day is excluded in full. The complete hourly grid is retained with missing values, and any affected forecasting window is excluded. This conservative policy avoids guessing how legacy daylight-saving rows map to UTC; full DST reconstruction is outside this edition's scope.
- Timestamps label the start of local hourly intervals and are timezone-naive. The input `Hour` is treated as a one-based hour-ending label on accepted 24-hour dates. Do not combine authorities or weather feeds using these labels without verified timezone metadata.
- Missing, non-finite, negative or above-bound demand is marked missing, never silently clipped or imputed. Targets are unsmoothed observed demand.
- Weather and IPMAN files are not used in this edition. Their geographic/timezone alignment and historical publication availability must be established before inclusion.
- Evaluation is rolling and retrospective: observations preceding each target are assumed available. Fixed-origin day-ahead forecasting and simulation of EIA reporting latency are outside this edition's scope.
- The LSTM and Transformer results depend on the input representation and training budget. Temporal Fusion Transformer and the legacy R pipeline are outside the verified scope of this edition.
- The published verification covers local execution and automated tests. Production-readiness assessment and independent validation of the related article's results are outside that scope.

See [METHODS.md](docs/METHODS.md) and [VALIDATION.md](docs/VALIDATION.md) for the precise implementation and verification scope.

## Attribution and citation

Please cite both authors in this order: **Lei Xing and Zohreh Kaheh**. [AUTHORS.md](AUTHORS.md) describes the original undergraduate contribution and Dr Kaheh's supervision, teaching of the concepts and methodology, guidance of the initial implementation, and contributions to code improvement and validation.

Software version **0.1.0**, released on **13 October 2026**, is preserved in [Zenodo](https://zenodo.org/records/23335492). See the [verification record](docs/VALIDATION.md) for the published test results.

- **Version DOI:** [10.5281/zenodo.23335492](https://doi.org/10.5281/zenodo.23335492) — identifies this specific archived software release.
- **Concept DOI:** [10.5281/zenodo.23335491](https://doi.org/10.5281/zenodo.23335491) — identifies the software across archived versions and resolves to the latest version.

> Xing, L., & Kaheh, Z. (2026). *Short-Term Load Forecasting Benchmark: Supervised Research Portfolio* (Version 0.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.23335492

Use [CITATION.cff](CITATION.cff), [CITATION.bib](CITATION.bib), or GitHub's **Cite this repository** menu. Cite the software version actually consulted; include a commit identifier if discussing later changes on `main`.

The archive contains exactly the 18 tracked files at release commit `416c34e43046a4905cdb435c8138d6d9f5b70414`. DOI citation metadata were added to `main` after registration and are not part of that archived snapshot. The release tag has not been moved. See [archive provenance](docs/ARCHIVING.md).

Related publication: Xing, L., and Kaheh, Z. (2026). *Fair Benchmarking in Short-Term Load Forecasting*. Artificial Intelligence for Engineering. [doi:10.1049/aie2.70011](https://doi.org/10.1049/aie2.70011).

Use the software DOI for this benchmark and the article DOI for the paper. The benchmark has its own data selection and experimental settings, so its outputs cannot be treated as a reproduction of the published results.

## Rights

No open-source software license has been assigned. See [RIGHTS.md](RIGHTS.md). Third-party data and dependencies have their own terms. Public visibility and a citation request do not grant additional reuse permissions.

