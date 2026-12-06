"""Chronological CSE model selection on the published ordinal dataset."""

import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import confusion_matrix, f1_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from src.data import HORIZONS, ROOT
from src.dataset_release import (BAND_SIZE, BANKS, CALENDAR_CSV, FEATURES, LABEL, RANK,
                                 SCENARIOS_CSV, TARGET, TRAINING_CSV)
from src.report import decision_schedules

ARTIFACTS = ROOT / "artifacts_ensemble"
REPORTS = ROOT / "reports/ensemble"
FIRST = pd.Timestamp("2012-01-01")
MIDDLE = pd.Timestamp("2019-01-01")
RECENT = pd.Timestamp("2023-01-01")
PERIODS = ["2012–2018", "2020–2022", "2023–2026"]
CATBOOST, PLS, HYBRID, LAGGARD = "CatBoost", "PLS", "CatBoost–PLS ensemble", "60-session laggard"
SETTINGS = [
    {"depth": 2, "iterations": 45, "learning_rate": .06, "l2_leaf_reg": 10},
    {"depth": 3, "iterations": 65, "learning_rate": .045, "l2_leaf_reg": 12},
    {"depth": 4, "iterations": 90, "learning_rate": .04, "l2_leaf_reg": 16},
]
WEIGHTS = (.15, .30, .50, 1.0)
BANK_FEATURES = [f"bank_{symbol}" for symbol in BANKS]
COLUMNS = FEATURES + BANK_FEATURES


def read_training():
    return pd.read_csv(TRAINING_CSV, parse_dates=["date", "target_end", "matures"]).sort_values(["date", "symbol"])


def inputs(frame):
    encoding = {key: frame.symbol.eq(symbol).astype(int) for key, symbol in zip(BANK_FEATURES, BANKS, strict=True)}
    return frame[FEATURES].assign(**encoding)


def history_at(data, cut):
    eligible = data.loc[data.matures.lt(cut)]
    recent = eligible.loc[eligible.date.ge(cut - pd.DateOffset(years=5))]
    return recent if recent.date.nunique() >= 60 else eligible


def windows(data, selected_dates):
    for month, rows in selected_dates.groupby(selected_dates.date.dt.to_period("M")):
        cut = month.start_time
        train = history_at(data, cut)
        if train.date.nunique() >= 100:
            assert train.matures.max() < cut <= rows.date.min()
            yield cut, train, rows


def fit_catboost(x, y, settings):
    model = CatBoostRegressor(**settings, loss_function="RMSE", random_seed=27, thread_count=1,
                              verbose=False, allow_writing_files=False)
    return model.fit(x, y)


def fit_pls(x, y):
    return make_pipeline(StandardScaler(), PLSRegression(n_components=6, scale=False)).fit(x, y)


def pick_rows(frame):
    return frame.sort_values(["date", "score", "symbol"], ascending=[True, False, True]).drop_duplicates("date")


def origins(data):
    older = data.date.lt(MIDDLE) & data.matures.lt(MIDDLE)
    middle = data.date.ge(MIDDLE) & data.date.lt(RECENT) & data.matures.lt(RECENT)
    matched = data.loc[data.date.ge(FIRST) & (older | middle | data.date.ge(RECENT))].copy()
    matched["period"] = np.select([matched.date.lt(MIDDLE), matched.date.lt(RECENT)], PERIODS[:2], default=PERIODS[-1])
    return matched


def tune(data, observed):
    development = observed.loc[observed.date.lt(RECENT)]
    sampled_dates = development.date.drop_duplicates().iloc[::9]
    sample = development.loc[development.date.isin(sampled_dates)]
    trials = []
    for configuration, settings in enumerate(SETTINGS, 1):
        predictions = []
        for _, train, validation in windows(data, sample):
            x, y = inputs(train), train[TARGET] * BAND_SIZE
            vx = inputs(validation)
            linear = fit_pls(x, y).predict(vx).ravel()
            tree = fit_catboost(x, y, settings).predict(vx)
            predictions.append(validation[["date", "symbol", "period", LABEL, TARGET]].assign(linear=linear, tree=tree))
        merged = pd.concat(predictions)
        for weight in WEIGHTS:
            scores = merged.assign(score=(1 - weight) * merged.linear + weight * merged.tree)
            selected = pick_rows(scores)
            means = selected.groupby("period")[LABEL].mean()
            trials.append({"trial": configuration, **settings, "catboost_weight": weight, "dates": len(selected),
                           "earlier_hit": float(means.iloc[0]), "middle_hit": float(means.iloc[1]),
                           "mean_hit": float(means.mean()),
                           "mae_pp": 100 * mean_absolute_error(scores[TARGET] * BAND_SIZE, scores.score)})
        print(f"Completed pre-2023 walk-forward checks for configuration {configuration}.", flush=True)
    table = pd.DataFrame(trials).sort_values(["mean_hit", "mae_pp", "trial"], ascending=[False, True, True])
    best = table.iloc[0]
    return table, SETTINGS[int(best.trial) - 1], float(best.catboost_weight)


def backtest(data, observed, settings, weight):
    all_scores = []
    for cut, train, test in windows(data, observed):
        train_x, target = inputs(train), train[TARGET] * BAND_SIZE
        x = inputs(test)
        linear = fit_pls(train_x, target).predict(x).ravel()
        tree = fit_catboost(train_x, target, settings).predict(x)
        predictions = {PLS: linear, CATBOOST: tree, HYBRID: (1 - weight) * linear + weight * tree,
                       LAGGARD: -test[RANK].to_numpy()}
        subset = test[["date", "symbol", "period", LABEL, TARGET, "leader", "matures"]]
        forecasts = [subset.assign(model=name, score=values, cutoff=cut, latest_label=train.matures.max())
                     for name, values in predictions.items()]
        all_scores.extend(forecasts)
    return pd.concat(all_scores, ignore_index=True)


def evaluate(scores):
    picks = pd.concat([pick_rows(frame) for _, frame in scores.groupby("model")], ignore_index=True)
    assert picks.groupby("date").model.nunique().eq(4).all()
    hits = picks.groupby(["model", "period"], as_index=False).agg(dates=("date", "size"), hits=(LABEL, "sum"))
    rates = picks.assign(year=picks.date.dt.year).groupby(["model", "period", "year"])[LABEL].mean()
    hits = hits.merge(rates.groupby(level=["model", "period"]).mean().rename("year_weighted_rate").reset_index())
    calendar = pd.DatetimeIndex(pd.read_csv(CALENDAR_CSV, parse_dates=["date"]).date)
    duration = HORIZONS["3 months"]
    schedule = decision_schedules(calendar[calendar >= FIRST], duration, calendar)
    for _, phase in schedule.groupby("phase"):
        assert (phase.date.iloc[1:].to_numpy() >= (phase.date.iloc[:-1] + duration).to_numpy()).all()
    quarters = picks.loc[picks.date.ge(MIDDLE)].merge(schedule, on="date", validate="many_to_one").groupby(
        ["model", "phase"], as_index=False,
    ).agg(dates=("date", "size"), hits=(LABEL, "sum"))

    measures = []
    for (name, period), frame in scores.groupby(["model", "period"]):
        leader = picks.loc[picks.model.eq(name) & picks.period.eq(period)]
        top_two = frame.sort_values(["date", "score", "symbol"], ascending=[True, False, True]).groupby("date").head(2)
        row = {"model": name, "period": period, "bank_rows": len(frame), "peer_hits": int(leader[LABEL].sum()),
               "exact_winner_rate": float(leader.leader.mean()),
               "top_two_winner_rate": float(top_two.groupby("date").leader.max().mean())}
        if name != LAGGARD:
            actual, pred = frame[TARGET] * BAND_SIZE, frame.score
            guess = pred.gt(0)
            tn, fp, fn, tp = confusion_matrix(frame[LABEL], guess, labels=[0, 1]).ravel()
            row.update({"mae_pp": 100 * mean_absolute_error(actual, pred),
                        "rmse_pp": 100 * np.sqrt(mean_squared_error(actual, pred)),
                        "direction_f1": f1_score(frame[LABEL], guess, zero_division=0),
                        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
        measures.append(row)
    years = picks.assign(year=picks.date.dt.year).groupby(["model", "year"], as_index=False).agg(
        dates=("date", "size"), hits=(LABEL, "sum"),
    )
    return picks, hits, quarters, pd.DataFrame(measures), years


def package(data, settings, weight):
    latest = pd.read_csv(SCENARIOS_CSV, parse_dates=["date"])
    origin = latest.date.max()
    cutoff = origin.to_period("M").start_time
    train = history_at(data, cutoff)
    assert train.matures.max() < cutoff <= origin
    x, y = inputs(train), train[TARGET] * BAND_SIZE
    linear, tree = fit_pls(x, y), fit_catboost(x, y, settings)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    tree.save_model(str(ARTIFACTS / "catboost.cbm"))
    tree.save_model(str(ARTIFACTS / "catboost.json"), format="json")
    coef = linear[-1].coef_.ravel() / linear[0].scale_
    intercept = float(linear.predict(pd.DataFrame([[0] * len(COLUMNS)], columns=COLUMNS)).item())
    x_latest = inputs(latest)
    tree_shap = tree.get_feature_importance(Pool(x_latest), type="ShapValues")
    independent_linear_shap = (x_latest - x.mean()).to_numpy() * coef
    reference = float(intercept + np.sum(x.mean().to_numpy() * coef))
    combined_shap = (1 - weight) * independent_linear_shap + weight * tree_shap[:, :-1]
    baseline = (1 - weight) * reference + weight * tree_shap[:, -1]
    score = (1 - weight) * linear.predict(x_latest).ravel() + weight * tree.predict(x_latest)
    np.testing.assert_allclose(baseline + combined_shap.sum(axis=1), score, atol=1e-10)
    snapshots = []
    for i, item in enumerate(latest.to_dict("records")):
        snapshots.append({"bank": item["symbol"], "inputs": {field: int(item[field]) for field in FEATURES},
                          "score": float(score[i]), "reference": float(baseline[i]), "shap": combined_shap[i].tolist()})
    result = {"candidate": CATBOOST if weight == 1 else HYBRID, "config": settings,
              "catboost_weight": weight, "fields": COLUMNS, "snapshot": str(origin.date()),
              "cutoff": str(cutoff.date()), "last_matured_target": str(train.matures.max().date()),
              "training_dates": int(train.date.nunique()), "snapshots": snapshots,
              "linear": {"coef": coef.tolist(), "intercept": intercept}}
    (ARTIFACTS / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    data = read_training()
    observed = origins(data)
    trials, settings, weight = tune(data, observed)
    scores = backtest(data, observed, settings, weight)
    picks, hits, quarters, metrics, years = evaluate(scores)
    REPORTS.mkdir(parents=True, exist_ok=True)
    for name, table in {"tuning": trials, "periods": hits, "quarterly": quarters,
                        "metrics": metrics, "picks": picks, "years": years}.items():
        table.to_csv(REPORTS / f"{name}.csv", index=False, float_format="%.12g")
    package(data, settings, weight)
    print(hits.to_string(index=False))
    print(quarters.to_string(index=False))
    print(metrics.loc[metrics.period.eq(PERIODS[-1])].round(4).to_string(index=False))
    print(f"Selected on pre-2023 forecasts: CatBoost weight {weight:g}, {settings}.")


if __name__ == "__main__":
    main()
