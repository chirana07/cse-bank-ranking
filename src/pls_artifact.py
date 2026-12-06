"""Package the latest PLS prediction, both explanations, and historical replay."""

import json

import joblib
import numpy as np
import pandas as pd

from src.artifact import FEATURE_NAMES, LABELS, day
from src.data import PRICE_PATH
from src.lime_explanation import explain_forecast
from src.models import CHECK, LAGGARD
from src.pls import (
    ARTIFACTS, CANDIDATE, COMPONENTS, HORIZON, PLS, REPORTS, checked_explanation, fit_pair, load_frames,
    shap_explainer, training_window,
)

from src.pls_backtest import TUNED

EXTRA_NAMES = {
    "relative_30": "30-session return versus peers", "relative_90": "90-session return versus peers",
    "up_fraction_60": "Share of up sessions over 60 sessions",
    "traded_value_vs_median": "Recent traded value versus its median",
    "relative_traded_value": "Traded value trend versus peers",
    "volatility_ratio_20_to_60": "20-to-60-session volatility ratio",
    "own_return_60_relative_to_history": "60-session return versus own history",
}
NAMES = {**FEATURE_NAMES, **EXTRA_NAMES}


def historical_replay():
    picks = pd.read_csv(REPORTS / "picks.csv", parse_dates=["date", "matures"])
    picks = picks.loc[picks.date.ge(CHECK) & picks.model.isin([CANDIDATE, LAGGARD])]
    examples = []
    for _, frame in picks.groupby(picks.date.dt.to_period("M")):
        pair = frame.loc[frame.date.eq(frame.date.min())].set_index("model")
        decision = pair.loc[CANDIDATE]
        record = {"date": day(decision.date), "end": day(decision.matures)}
        for key, choice in (("model", decision), ("baseline", pair.loc[LAGGARD])):
            record[key] = {
                "symbol": choice.symbol.split(".")[0], "return": float(choice.future_return),
                "excess": float(choice.peer_excess), "win": bool(choice.hit),
            }
        examples.append(record)
    return examples[::-1]


def recent_diagnostics():
    picks = pd.read_csv(REPORTS / "picks.csv")
    recent = picks.loc[picks.period.eq("2023–2026") & picks.model.isin([CANDIDATE, LAGGARD])]
    counts = recent.groupby(["model", "year"], as_index=False).agg(dates=("date", "size"), hits=("hit", "sum"))
    symbols = [f"{code}.N0000" for code in LABELS]
    models = [CANDIDATE, LAGGARD]
    distribution = recent.groupby(["model", "symbol"]).size().reindex(pd.MultiIndex.from_product(
        [models, symbols], names=["model", "symbol"],
    ), fill_value=0).rename("picks").reset_index()
    distribution["dates"] = distribution.groupby("model").picks.transform("sum")
    distribution["symbol"] = distribution.symbol.str.split(".").str[0]
    paired = recent.pivot(index="date", columns="model", values="hit")
    return {"years": counts.to_dict("records"), "picks": distribution.to_dict("records"),
            "model_only_hits": int((paired[CANDIDATE] & ~paired[LAGGARD]).sum()),
            "benchmark_only_hits": int((~paired[CANDIDATE] & paired[LAGGARD]).sum())}


def decision_snapshot(model, train, origin, fields, closes):
    values = model.predict(origin).ravel()
    processor, explainer = shap_explainer(model, train)
    explanations = checked_explanation(model, processor, explainer, origin)
    lime = explain_forecast(model, train, origin, fields)
    banks = []
    for i, row in enumerate(origin.itertuples(index=False)):
        symbol = row.symbol.split(".")[0]
        contributions = [{"label": NAMES[field], "value": float(value)}
                         for field, value in zip(fields, explanations.values[i, :len(fields)], strict=True)]
        contributions.append({"label": "Bank identity", "value": float(explanations.values[i, len(fields):].sum())})
        local = lime[i]
        banks.append({
            "symbol": symbol, "name": LABELS[symbol], "close": float(closes.loc[row.symbol]),
            "return_60": float(row.return_60), "score": float(values[i]),
            "shap_reference": float(explanations.base_values[i]),
            "contributions": sorted(contributions, key=lambda part: -abs(part["value"])),
            "lime": {"score": local["local_score"], "r2": local["local_r2"],
                     "weights": [{"label": NAMES[field], "value": value} for field, value in local["weights"]]},
        })
    return sorted(banks, key=lambda bank: (-bank["score"], bank["symbol"]))


def package():
    selected = json.loads((REPORTS / "selection.json").read_text())
    past, labels = load_frames()
    latest = past.date.max()
    origin = past.loc[past.date.eq(latest)].sort_values("symbol").reset_index(drop=True)
    cutoff = latest.to_period("M").start_time
    train = training_window(labels, cutoff)
    assert len(origin) == 5 and train.matures.max() < cutoff <= latest
    _, model, fields = fit_pair(train)
    raw = pd.read_csv(PRICE_PATH, parse_dates=["date"])
    closes = raw.loc[raw.date.eq(latest)].set_index("symbol").close
    banks = decision_snapshot(model, train, origin, fields, closes)
    baseline_pick = origin.sort_values(["return_60", "symbol"]).symbol.iloc[0].split(".")[0]
    payload = {
        "selected": selected,
        "models": {"full_pls": PLS, "ridge": TUNED},
        "forecast": {"origin": day(latest), "snapshot_end": day(raw.date.max()), "fit_cutoff": day(cutoff),
                     "last_matured_target": day(train.matures.max()), "training_dates": train.date.nunique(),
                     "components": COMPONENTS, "fields": [{"key": field, "label": NAMES[field]} for field in fields],
                     "benchmark_pick": baseline_pick, "benchmark_rule": LAGGARD, "banks": banks},
        "periods": pd.read_csv(REPORTS / "periods.csv").to_dict("records"),
        "quarterly": pd.read_csv(REPORTS / "quarterly.csv").to_dict("records"),
        "diagnostics": recent_diagnostics(),
        "replay": historical_replay(),
    }
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump({"model": model, "name": CANDIDATE, "horizon": HORIZON, "cutoff": day(cutoff),
                 "fields": fields}, ARTIFACTS / "model.joblib", compress=3)
    origin[["symbol", *fields]].to_csv(ARTIFACTS / "model_input.csv", index=False, float_format="%.15g")
    (ARTIFACTS / "dashboard.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"{HORIZON}, {CANDIDATE}: {banks[0]['symbol']} at {day(latest)}. SHAP and LIME for all five banks.")


if __name__ == "__main__":
    package()
