import json

import joblib
import numpy as np
import pandas as pd

from src.app import app
from src.pls import ARTIFACTS, CANDIDATE, COMPONENTS, FEATURE_BUDGET, HORIZON, REPORTS


def test_selected_pls_artifacts_agree_with_dashboard_and_matured_backtest():
    details = json.loads((ARTIFACTS / "dashboard.json").read_text())
    forecast = details["forecast"]
    bundle = joblib.load(ARTIFACTS / "model.joblib")
    inputs = pd.read_csv(ARTIFACTS / "model_input.csv")
    banks = sorted(forecast["banks"], key=lambda bank: bank["symbol"])
    assert details["selected"]["model"] == bundle["name"] == CANDIDATE
    assert details["selected"]["horizon"] == bundle["horizon"] == HORIZON
    assert [item["key"] for item in forecast["fields"]] == bundle["fields"]
    assert len(bundle["fields"]) == FEATURE_BUDGET
    assert len(banks) == 5
    assert bundle["model"][-1].n_components == COMPONENTS
    np.testing.assert_allclose(bundle["model"].predict(inputs).ravel(), [bank["score"] for bank in banks])
    for bank in banks:
        result = bank["shap_reference"] + sum(part["value"] for part in bank["contributions"])
        np.testing.assert_allclose(result, bank["score"], atol=1e-10)
        np.testing.assert_allclose(bank["lime"]["score"], bank["score"], atol=1e-4)
    assert forecast["last_matured_target"] < forecast["fit_cutoff"] <= forecast["origin"]

    picks = pd.read_csv(REPORTS / "picks.csv")
    assert picks.groupby("date").model.nunique().eq(4).all()
    assert picks.last_training_target.lt(picks.cutoff).all()
    assert picks.cutoff.le(picks.date).all()
    assert picks.target_end.le(picks.matures).all()
    assert picks.date.lt(picks.target_end).all()
    scored = picks.loc[picks.model.eq(CANDIDATE) & picks.period.eq("2023–2026")]
    assert int(scored.hit.sum()) == details["selected"]["recent_hits"]
    assert len(scored) == details["selected"]["recent_dates"]


def test_pls_dashboard_and_api_serve_the_same_candidate():
    with app.test_client() as client:
        response = client.get("/api/forecast")
        assert response.status_code == 200
        assert response.json["model"] == CANDIDATE
        assert response.json["horizon"] == HORIZON
        assert len(response.json["forecast"]["banks"]) == 5
        page = client.get("/earlier-pls.html")
        assert page.status_code == 200
        assert b"Partial Least Squares" in page.data
        assert b"Quarterly checks" in page.data
        assert b'id="explain-method"' in page.data
        assert b'name="explanation-method" value="shap" checked' in page.data
        assert b'name="explanation-method" value="lime"' in page.data
