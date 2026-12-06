# CSE Bank Ranking

A three-calendar-month forecasting study and interactive app for five voting shares on the Colombo Stock Exchange. The CatBoost–PLS ensemble predicts a bank’s price return minus the average return of the other four banks. The app shows that gap as a percentage of the starting value. For example, +2% means a bank starting at Rs. 100 is forecast to finish Rs. 2 above its four peers’ average, if each also starts at Rs. 100.

- [Public prediction app on Vercel](https://cse-bank-ranking.vercel.app/) · [Predict API example](https://cse-bank-ranking.vercel.app/api/predict?bank=COMB) · [GitHub Pages copy](https://chirana07.github.io/cse-bank-ranking/)
- [Published dataset and data card on Hugging Face](https://huggingface.co/datasets/Chirana/cse-bank-outperformance) · [Identical training CSV and companion files on GitHub](https://github.com/chirana07/cse-bank-ranking/tree/main/data/published) · [Original data sources](data/raw/README.md)
- [Evaluation and methodology](RESULTS.md) · [End-to-end model walkthrough notebook](CSE%20Model%20Walkthrough.ipynb)

## Run the app

In the web app, choose a bank and select **Predict**. The app uses the selected bank’s market data from 19 November 2026. Open **How the model got this score** to see how SHAP explains the prediction. **Two ways to pick a bank** compares the model and the simple rule on the same market snapshot. [Feature band definitions](data/published/#feature-bands)

Open **Historical replay** to compare the ensemble and the 60-session laggard on a scored historical date. The replay shows saved walk-forward predictions and observed outcomes from the published dataset.

To run the same app locally, use Python 3 and run:

```sh
make serve
```

Open [localhost on port 8768](http://127.0.0.1:8768/) after starting the server. On macOS, double-click **Start Ranking Demo.command** to start the server and open the page. The dashboard loads its JavaScript modules through this HTTP address.

To run the dashboard with the PLS study’s local forecast API, use `uv run --frozen python -m src.app`. Both servers open the same prediction page and PLS study from `docs/`. Run one server at a time on port 8768.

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

Open the [local MLflow UI](http://127.0.0.1:5056/) and choose **CSE CatBoost–PLS ranking**.

Vercel hosts the dashboard and its prediction API. The GitHub Pages copy and local dashboard run the same exported model in the browser. [Verify CSE ranking](https://github.com/chirana07/cse-bank-ranking/actions/workflows/local-reproduction.yml) checks the release on each push. Select **Run workflow** to train from the published CSV, verify the regenerated site, and save the model, evaluation and site as a downloadable artifact.

The training workflow logs to MLflow on the runner by default. To use a hosted MLflow server, configure the repository variable `MLFLOW_TRACKING_URI` and the Actions secrets `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` as required by your provider. The same tracking URI can be used with `make track` locally.

## Vercel deployment

For a Vercel deployment, use a clean checkout and deploy the project with `npx vercel deploy --prod`. The configuration serves `docs/` and provisions the ensemble prediction function. The dashboard on a `vercel.app` domain calls `GET /api/predict?bank=COMB`. The response includes the market snapshot date and the ensemble, PLS and CatBoost estimates as decimal return gaps. The function uses the same fitted model and saved bank inputs as the GitHub Pages app.

## PLS study

The [PLS study](https://chirana07.github.io/cse-bank-ranking/earlier-pls.html) uses continuous input features. Its [walkthrough notebook](PLS%20Walkthrough.ipynb) and [source manifests](data/raw/) document that setup. The [ensemble evaluation](RESULTS.md) compares PLS, CatBoost and the ensemble on the shared published dataset.
