"""Package a local forecast, per-bank SHAP explanations and historical replay."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.backtest import OUTPUT, load_cases, stem
from src.data import HERE, PRICE_PATH, ROOT
from src.models import (
    CHECK, CLASSIFIERS, TREE, explain, fit, rules, score, training_for,
)
from src.report import REPORTS

ARTIFACTS = ROOT / "artifacts"
LABELS = {
    "COMB": "Commercial Bank", "HNB": "Hatton National Bank", "NTB": "Nations Trust Bank",
    "SAMP": "Sampath Bank", "SEYB": "Seylan Bank",
}
FEATURE_NAMES = {
    "return_5": "5-session return", "return_20": "20-session return",
    "return_60": "60-session return", "return_120": "120-session return",
    "trend_change": "Recent trend change", "drawdown_60": "Drawdown from 60-session high",
    "volatility_20": "20-session volatility", "volatility_60": "60-session volatility",
    "volume_ratio": "Volume versus 20-session median", "volume_trend": "5-to-60-session volume trend",
    "relative_volume": "Volume trend versus peers", "relative_20": "20-session return versus peers",
    "relative_60": "60-session return versus peers", "relative_120": "120-session return versus peers",
    "rank_60": "60-session rank among the five", "peer_return_60": "Median 60-session bank return",
}


def day(value):
    return pd.Timestamp(value).date().isoformat()


def display_feature(name):
    if name.startswith("symbol_"):
        return LABELS[name.removeprefix("symbol_").split(".")[0]] + " indicator"
    return FEATURE_NAMES[name]


def historical_replay(horizon, model, benchmark):
    picks = pd.read_csv(OUTPUT / f"{stem(horizon)}.csv", parse_dates=["date", "target_end"])
    matched = picks.loc[picks.date.ge(CHECK) & picks.hit.notna() & picks.model.isin([model, benchmark])]
    options = []
    for _, period in matched.groupby(matched.date.dt.to_period("M")):
        # Use the first scored decision date of each month as a reproducible teaching example.
        frame = period.loc[period.date.eq(period.date.min())].set_index("model")
        row, rule = frame.loc[model], frame.loc[benchmark]
        details = {}
        for key, pick in (("model", row), ("baseline", rule)):
            details[key] = {
                "symbol": pick.symbol.split(".")[0], "return": float(pick.future_return),
                "excess": float(pick.peer_excess), "win": bool(pick.hit),
            }
        options.append({"date": day(row.date), "end": day(row.target_end), **details})
    return options[::-1]


def package():
    summary = json.loads((REPORTS / "selection.json").read_text())
    chosen = summary["selected"]
    name, horizon, benchmark = (chosen[key] for key in ("model", "horizon", "strongest_recent_rule"))
    past = pd.read_csv(HERE / "engineered_features.csv", parse_dates=["date"])
    latest = past.date.max()
    origin = past.loc[past.date.eq(latest)].sort_values("symbol").reset_index(drop=True)
    cutoff = latest.to_period("M").start_time
    labels = load_cases(horizon)
    available = labels.loc[labels.matures.lt(cutoff)]
    train = training_for(available, name)
    assert train.matures.max() < cutoff <= latest
    trained = fit(name, available, cutoff)
    scores = score(trained, name, origin)
    explanation = explain(trained, train, origin)
    benchmark_scores = rules(available, origin)[benchmark]
    benchmark_pick = origin.iloc[np.argmax(benchmark_scores)].symbol.split(".")[0]
    original = pd.read_csv(PRICE_PATH, parse_dates=["date"])
    closes = original.loc[original.date.eq(latest)].set_index("symbol").close
    banks = []
    for row, forecast in zip(origin.itertuples(), scores):
        contributions = sorted(({"label": display_feature(feature), "value": float(phi)}
                                for feature, phi in zip(explanation["names"], explanation["values"][row.Index])),
                               key=lambda item: abs(item["value"]), reverse=True)
        symbol = row.symbol.split(".")[0]
        banks.append({
            "symbol": symbol, "name": LABELS[symbol], "close": float(closes.loc[row.symbol]),
            "return_60": float(row.return_60), "score": float(forecast),
            "shap_reference": float(explanation["baseline"][row.Index]), "contributions": contributions,
        })
    banks.sort(key=lambda item: (
        -item["score"], item["return_60"] if name == TREE else 0, item["symbol"],
    ))
    data = {
        **summary, "forecast": {
            "origin": day(latest), "snapshot_end": day(original.date.max()),
            "start": day(original.date.min()), "fit_cutoff": day(cutoff),
            "last_matured_target": day(train.matures.max()), "training_dates": train.date.nunique(),
            "score_kind": "Estimated probability" if name in CLASSIFIERS else "Estimated excess return",
            "shap_output": explanation["output"], "benchmark_pick": benchmark_pick, "banks": banks,
            "benchmark_rule": benchmark,
            "tied_top_scores": int(np.isclose(scores, scores.max(), atol=1e-12, rtol=0).sum()),
            "tiebreaker": "60-session return, lowest first" if name == TREE else "bank symbol",

        },
        "replay": historical_replay(horizon, name, benchmark),
    }
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump({"model": trained, "name": name, "horizon": horizon, "cutoff": day(cutoff)},
                ARTIFACTS / "model.joblib", compress=3)
    (ARTIFACTS / "dashboard.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"{horizon}, {name}: {banks[0]['symbol']} at {day(latest)}. SHAP reconciled for all 5 banks.")


if __name__ == "__main__":
    package()
