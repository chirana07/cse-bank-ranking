"""Log the deployed PLS estimator and its evaluation in the local MLflow registry."""

import hashlib
import json

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from src.data import PRICE_PATH, ROOT
from src.pls import ARTIFACTS, COMPONENTS, REPORTS

MODEL_NAME = "cse-bank-ranking-candidate"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def track():
    directory = ROOT / ".mlflow"
    directory.mkdir(exist_ok=True)
    uri = "sqlite:///" + str(directory / "mlflow.db")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    mlflow.set_experiment("CSE bank ranking")
    payload = json.loads((ARTIFACTS / "dashboard.json").read_text())
    selected, forecast = payload["selected"], payload["forecast"]
    model_path = ARTIFACTS / "model.joblib"
    package = joblib.load(model_path)
    input_example = pd.read_csv(ARTIFACTS / "model_input.csv")
    with mlflow.start_run(run_name=f"{selected['horizon']} · {selected['model']}") as run:
        mlflow.log_params({
            "horizon": selected["horizon"], "model": selected["model"], "benchmark": selected["benchmark"],
            "components": COMPONENTS, "numeric_features": len(package["fields"]),
            "selected_inputs": "|".join(package["fields"]), "forecast_origin": forecast["origin"],
            "training_cutoff": forecast["fit_cutoff"], "last_matured_target": forecast["last_matured_target"],
            "dataset_sha256": sha256(PRICE_PATH),
            "corporate_actions_sha256": sha256(PRICE_PATH.parent / "corporate_actions.csv"),
            "model_sha256": sha256(model_path),
        })
        mlflow.log_metrics({key: float(selected[key]) for key in (
            "matched_dates", "recent_dates", "recent_hits", "recent_benchmark_hits",
            "recent_equal_year_hit_rate", "recent_benchmark_equal_year_hit_rate",
            "recent_exact_winner_rate", "recent_top_two_winner_rate", "recent_mae_pp", "recent_rmse_pp",
            "quarterly_wins", "quarterly_schedules",
        )})
        for name in ("selection.json", "periods.csv", "quarterly.csv", "metrics.csv", "training_inputs.csv"):
            mlflow.log_artifact(str(REPORTS / name), artifact_path="evaluation")
        mlflow.log_artifact(str(ARTIFACTS / "dashboard.json"), artifact_path="demo")
        info = mlflow.sklearn.log_model(
            package["model"], name="estimator", registered_model_name=MODEL_NAME, input_example=input_example,
            serialization_format="skops", skops_trusted_types=["numpy.dtype"],
        )
        client = MlflowClient()
        versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
        version = next(item for item in versions if item.run_id == run.info.run_id)
        loaded = mlflow.sklearn.load_model(info.model_uri)
        np.testing.assert_allclose(loaded.predict(input_example), package["model"].predict(input_example))
        client.set_registered_model_alias(MODEL_NAME, "candidate", version.version)
        print(f"{MODEL_NAME}@candidate → v{version.version}; run {run.info.run_id}. Registry predictions verified.")


if __name__ == "__main__":
    track()
