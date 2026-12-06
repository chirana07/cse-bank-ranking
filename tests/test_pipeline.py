import json

import joblib
import numpy as np
import pandas as pd

from src.app import SITE, app
from src.artifact import ARTIFACTS
from src.backtest import OUTPUT, load_cases, stem
from src.data import HERE, HORIZONS
from src.models import CHECK, MODELS, RULES, explain, score, training_for
from src.report import REPORTS, decision_schedules


def test_matured_predictions_and_matching_dates():
    for name in HORIZONS:
        data = pd.read_csv(OUTPUT / (stem(name) + ".csv"),
                           parse_dates=["date", "matures", "target_end", "latest_training_end", "cutoff"])
        assert data.groupby("date").model.nunique().eq(len(MODELS) + len(RULES)).all()
        assert data.latest_training_end.lt(data.cutoff).all()
        assert data.cutoff.le(data.date).all()
        scored = data.loc[data.hit.notna()]
        assert scored.target_end.le(scored.matures).all()
        assert scored.date.lt(scored.target_end).all()
        if not isinstance(HORIZONS[name], int):
            assert (scored.date + HORIZONS[name]).eq(scored.matures).all()


def test_schedules_do_not_use_overlapping_windows():
    calendar = pd.DatetimeIndex(pd.read_csv(HERE / "calendar.csv", parse_dates=["date"]).date)
    available = calendar[calendar >= CHECK]
    for n in (5, 20, pd.DateOffset(months=3), pd.DateOffset(months=12)):
        schedule = decision_schedules(available, n, calendar)
        assert not schedule.duplicated(["date"]).any()
        for _, batch in schedule.groupby("phase"):
            if isinstance(n, int):
                assert (np.diff(calendar.get_indexer(batch.date)) >= n).all()
            else:
                assert (batch.date.iloc[1:].to_numpy() >= (batch.date.iloc[:-1] + n).to_numpy()).all()


def test_packaged_forecast_and_shap_recompute():
    data = json.loads((ARTIFACTS / "dashboard.json").read_text())
    model = joblib.load(ARTIFACTS / "model.joblib")["model"]
    selected = data["selected"]
    past = pd.read_csv(HERE / "engineered_features.csv", parse_dates=["date"])
    rows = past.loc[past.date.eq(pd.Timestamp(data["forecast"]["origin"]))].sort_values("symbol")
    horizon, name = selected["horizon"], selected["model"]
    labels = load_cases(horizon)
    train = training_for(labels.loc[labels.matures.lt(pd.Timestamp(data["forecast"]["fit_cutoff"]))], name)
    recalculated = score(model, name, rows)
    expected = [bank["score"] for bank in sorted(data["forecast"]["banks"], key=lambda v: v["symbol"])]
    np.testing.assert_allclose(recalculated, expected)
    explanation = explain(model, train, rows)
    if explanation["output"] != "log odds":
        np.testing.assert_allclose(explanation["baseline"] + explanation["values"].sum(axis=1), expected)
    assert data["forecast"]["tied_top_scores"] == np.isclose(recalculated, recalculated.max(), atol=1e-12, rtol=0).sum()
    report = pd.read_csv(REPORTS / "horizon_comparison.csv")
    assert set(report.horizon) == set(HORIZONS)


def test_dashboard_routes():
    with app.test_client() as client:
        assert client.get("/health").json == {"ready": True}
        for path, file in (
            ("/", "index.html"),
            ("/index.html", "index.html"),
            ("/earlier-pls.html", "earlier-pls.html"),
            ("/static/ensemble_ui.mjs", "static/ensemble_ui.mjs"),
        ):
            with client.get(path) as response:
                assert response.status_code == 200
                assert response.data == (SITE / file).read_bytes()
