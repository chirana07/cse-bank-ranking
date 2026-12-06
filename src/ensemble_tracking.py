"""Track the reproducible ranking run and evaluation files in MLflow."""

import hashlib
import json
import os

import mlflow
import pandas as pd

from src.data import ROOT
from src.dataset_release import TRAINING_CSV
from src.ensemble import ARTIFACTS, HYBRID, PERIODS, REPORTS


def main():
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        tracking = ROOT / ".mlflow"
        tracking.mkdir(exist_ok=True)
        uri = f"sqlite:///{tracking / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("CSE CatBoost–PLS ranking")
    summary = json.loads((ARTIFACTS / "summary.json").read_text())
    periods = pd.read_csv(REPORTS / "periods.csv").set_index(["model", "period"])
    metrics = pd.read_csv(REPORTS / "metrics.csv").set_index(["model", "period"])
    comparison = (HYBRID, PERIODS[-1])
    result = periods.loc[comparison]
    recent = metrics.loc[comparison]
    with mlflow.start_run(run_name="Ordinal peer excess, three calendar months") as run:
        mlflow.log_params({**summary["config"], "catboost_weight": summary["catboost_weight"],
                           "fit_cutoff": summary["cutoff"], "training_dates": summary["training_dates"],
                           "dataset_sha256": hashlib.sha256(TRAINING_CSV.read_bytes()).hexdigest()})
        mlflow.log_metrics({"recent_peer_hit_rate": result.hits / result.dates, "recent_mae_pp": recent.mae_pp,
                            "recent_rmse_pp": recent.rmse_pp, "recent_direction_f1": recent.direction_f1})
        for name in ("summary.json", "catboost.cbm", "catboost.json"):
            mlflow.log_artifact(str(ARTIFACTS / name), artifact_path="model")
        for name in ("tuning.csv", "periods.csv", "quarterly.csv", "metrics.csv"):
            mlflow.log_artifact(str(REPORTS / name), artifact_path="evaluation")
        print(f"MLflow run: {run.info.run_id}")


if __name__ == "__main__":
    main()
