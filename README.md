# CSE Bank Ranking

A three-calendar-month forecasting study and interactive app for five voting shares on the Colombo Stock Exchange. The CatBoost–PLS ensemble predicts a bank’s price return minus the average return of the other four banks. The app shows that gap as a percentage of the starting value. For example, +2% means a bank starting at Rs. 100 is forecast to finish Rs. 2 above its four peers’ average, if each also starts at Rs. 100.

- [Public prediction app](https://chirana07.github.io/cse-bank-ranking/)
- [Published training dataset and data card](https://github.com/chirana07/cse-bank-ranking/tree/main/data/published) · [Hugging Face mirror](https://huggingface.co/datasets/Chirana/cse-bank-outperformance) · [Original data sources](data/raw/README.md)
- [Evaluation and methodology](RESULTS.md) · [Build walkthrough notebook](CSE%20Model%20Walkthrough.ipynb)

## Run the app

In the web app, choose a bank to load its saved 19 November 2026 feature bands. Select **Predict** to score those inputs. **Two ways to pick a bank** compares the model and the simple rule on the same market snapshot. Open **Edit the saved inputs** for optional what-if tests. The browser applies the exported CatBoost trees and PLS coefficients. Open **How the model got this score** to see the blend and the saved scenario’s SHAP explanation. [Feature band definitions](data/published/#feature-bands)

To run the same app locally, use Python 3 and run:

```sh
make serve
```

Open [localhost on port 8768](http://127.0.0.1:8768/). On macOS, **Start Ranking Demo.command** also starts the local server. The public GitHub Pages app and local server use the same files under `docs/`.

## Reproduce the model

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use Node.js 22 for the browser model tests.

```sh
uv sync --frozen
make pages
make test
make track
```

`make pages` runs the DVC ensemble stage and exports the web assets. `make ablation` repeats the SHAP-guided feature removal experiment. `make track` logs the DVC output to a local MLflow run, including the training dataset hash, fit parameters, evaluation results and model artifacts.

```sh
uv run --frozen dvc dag ensemble
uv run --frozen mlflow ui --backend-store-uri sqlite:///.mlflow/mlflow.db --host 127.0.0.1 --port 5056
```

Open the [local MLflow UI](http://127.0.0.1:5056/) and choose **CSE CatBoost–PLS ranking**. GitHub Actions verifies the public export on pushes. The optional workflow dispatch also retrains from the public CSV and regenerates the export.

## PLS study

The [PLS study](https://chirana07.github.io/cse-bank-ranking/earlier-pls.html) uses continuous input features. Its [walkthrough notebook](PLS%20Walkthrough.ipynb) and [source manifests](data/raw/) document that setup. The [ensemble evaluation](RESULTS.md) compares PLS, CatBoost and the ensemble on the shared published dataset.
