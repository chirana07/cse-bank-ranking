# CSE Bank Ranking

A dashboard that ranks five Sri Lankan banks by estimated outperformance over the next **three calendar months**. It uses **Partial Least Squares (PLS)** with eight components and 12 numeric features selected with SHAP at each monthly fit. The five banks are Commercial Bank, HNB, Nations Trust, Sampath and Seylan.

## Open the demo

Open the [public GitHub Pages dashboard](https://chirana07.github.io/cse-bank-ranking/) for the saved forecast. The evaluator bundle includes the exact market dataset and the local Flask demo. From that folder on macOS, double-click **Start Ranking Demo.command**, or use the terminal:

```sh
uv sync --frozen
make repro-pls
make serve
```

- **Forecast** shows five estimated peer-excess scores, the 60-session laggard benchmark and the date of the price snapshot. Select a bank and toggle **SHAP** or **LIME**.
- **Model evidence** shows the period and quarterly evaluation, the full-versus-reduced PLS comparison and numerical error metrics.
- **Historical replay** compares the model and baseline on the first scoreable forecast date of each available month.
- The [local forecast endpoint](http://127.0.0.1:8768/api/forecast) serves the same saved model output in JSON.

The saved price snapshot ends on 19 November 2026. The dashboard displays a forecast from that snapshot. The target is the chosen stock's price return minus the average of the four peers' price returns, excluding dividend income and trading costs.

## Repeat the MLOps workflow

```sh
make repro
make test
make audit
make track
uv run --frozen dvc dag pls_package
uv run --frozen mlflow ui --backend-store-uri sqlite:///.mlflow/mlflow.db --host 127.0.0.1 --port 5056
```

`make repro` runs the complete DVC graph, including the earlier horizon study. `make repro-pls` runs only the stages needed for the current dashboard. The stages prepare the screened price inputs, train and evaluate chronological PLS fits, then package the latest trained estimator, explanations and replay. GitHub Actions checks the deployed snapshot. Full model reproduction uses the evaluator bundle. The dev container can run the same commands in Codespaces once the two market CSVs are supplied.

Open the [local MLflow UI](http://127.0.0.1:5056) and choose **CSE bank ranking**. The run records data and model hashes, the selected features and evaluation files. The registry alias **candidate** points to the verified PLS estimator. The evaluator run uses the local registry. Use `make pages` in the evaluator folder to regenerate the static snapshot in `docs/` from the packaged model.

## Evidence and study material

In 2023–2026, the reduced PLS beat peer averages on **626 of 870** forecast dates. The full PLS got **624** and the 60-session laggard got **556**. These dates were used in development. The stricter quarterly comparisons and earlier-period scores are in the dashboard and report.

- [Executed PLS build notebook](PLS%20Walkthrough.ipynb), [viva guide](VIVA.md), and [audit with four figures](AUDIT.md)
- [PLS results and LIME experiments](research/resource_variations/RESULTS.md)
- [Earlier horizon study](RESULTS.md) and [its notebook](Walkthrough.ipynb)
- [Data provenance and source manifests](data/raw/) and [CSE archive documentation](https://github.com/TradeIQ-CSE/cse-dataset/blob/7903c390c1b94e050e62440e32b6a5b2d0c399e7/docs/historical_data.md)

[Submission index](SUBMISSION.md)
