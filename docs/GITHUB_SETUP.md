# Benchmark checks

The [test workflow](../.github/workflows/tests.yml) runs the dataset-independent checks. To run them locally, follow the [environment setup](../README.md#quick-start-without-research-data) and run these commands from the repository root with a fresh output directory.

```bash
python -m pytest -q
python -m load_forecasting.run --demo --epochs 2 --trees 20 --output-dir outputs/demo
```

Check that all nine predictors use the same target hours. The demo uses synthetic demand and only two training epochs. For an evaluation on historical data, follow the [EIA input guide](../data/README.md) and record the selected authority and split dates. Keep source CSVs, model weights and run outputs local.

The [verification record](VALIDATION.md) documents the tested configurations. [Archive details](ARCHIVING.md) link the version DOI to its source commit. The software and the related paper have separate citations in [CITATION.cff](../CITATION.cff).
