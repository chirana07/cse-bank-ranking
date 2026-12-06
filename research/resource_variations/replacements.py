"""Test distinct alternatives to lecture-covered ridge on matched CSE forecasts."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.cross_decomposition import PLSRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from research.long_horizon_validation.compare import rolling_history
from research.three_month_improvement.run import trailing_expansion
from src.backtest import load_cases
from src.data import HERE, KEY, inputs
from src.models import BANK, LAGGARD, pipeline

from .compare import BASIC, RICH, WORK, predictions, ridge_score, scored_origins, summaries
from .evaluate_ridge import TUNED, by_date, errors

COMPACT = ["return_60", "relative_90", "volatility_60", "relative_traded_value",
           "drawdown_60", "peer_return_60"]
CURVES = ["return_60", "relative_90", "volatility_60", "relative_traded_value"]


def spline_model(alpha, compact):
    columns = COMPACT if compact else BASIC
    smooth = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                           SplineTransformer(n_knots=4, degree=2, include_bias=False),
                           StandardScaler())
    linear = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    transformer = ColumnTransformer([
        ("smooth", smooth, CURVES),
        ("linear", linear, [field for field in columns if field not in CURVES]),
        ("bank", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["symbol"]),
    ])
    return make_pipeline(transformer, Ridge(alpha=alpha))


def candidate_models():
    candidates = {}
    for components in (1, 2, 4, 8):
        processor = pipeline(BANK, BASIC).steps[0][1]
        candidates[f"PLS · {components} components"] = make_pipeline(
            processor, PLSRegression(n_components=components, scale=False),
        )
    for components in (1, 2, 4):
        processor = pipeline(BANK, COMPACT).steps[0][1]
        candidates[f"PLS · compact · {components} components"] = make_pipeline(
            processor, PLSRegression(n_components=components, scale=False),
        )
    for compact in (False, True):
        for alpha in (25, 100):
            key = f"Spline additive · {'compact' if compact else 'rich'} · penalty {alpha}"
            candidates[key] = spline_model(alpha, compact)
    for length in (2.0, 4.0):
        processor = pipeline(BANK, COMPACT).steps[0][1]
        candidates[f"Gaussian process · length {length:g}"] = make_pipeline(
            processor, GaussianProcessRegressor(kernel=RBF(length), alpha=.5, optimizer=None, normalize_y=True),
        )
    return candidates


def prepare():
    price, volume, _, _, concerns, _ = inputs()
    extension = trailing_expansion(price, volume, concerns)
    raw = load_cases("3 months")
    labels = raw.merge(extension, on=KEY, validate="one_to_one")
    past = pd.read_csv(HERE / "engineered_features.csv", parse_dates=["date"]).merge(extension, on=KEY,
                                                                                   validate="one_to_one")
    frozen = pd.read_csv(WORK / "matched_picks.csv", parse_dates=["date"])
    dates = frozen.loc[frozen.model.eq(RICH), ["date", "period"]]
    return raw, labels, past.loc[past.date.isin(dates.date)], dates


def backtest(labels, rows):
    picks = []
    predictions_by_bank = []
    for month, block in rows.groupby(rows.date.dt.to_period("M")):
        cutoff = month.start_time
        train = rolling_history(labels.loc[labels.matures.lt(cutoff)], cutoff)
        assert train.matures.max() < cutoff <= block.date.min()
        sample_dates = train.date.drop_duplicates().sort_values().iloc[::-5]
        sampled = train.loc[train.date.isin(sample_dates)]
        estimates = {RICH: (ridge_score(train, block, BASIC), train),
                     TUNED: (ridge_score(train, block, BASIC, alpha=10), train),
                     LAGGARD: (-block.return_60.to_numpy(), train)}
        for name, model in candidate_models().items():
            history = sampled if name.startswith("Gaussian process") else train
            model.fit(history, history.peer_excess)
            estimates[name] = (model.predict(block).ravel(), history)
        for name, (estimate, history) in estimates.items():
            assert np.isfinite(estimate).all()
            picks.append(predictions(block, estimate, name, cutoff, history))
            predictions_by_bank.append(block[KEY].assign(model=name, score=estimate))
    return pd.concat(picks, ignore_index=True), pd.concat(predictions_by_bank, ignore_index=True)


def regression_and_ranking(scores, actual, dates):
    records = []
    rows = scores.merge(dates, on="date", validate="many_to_one").merge(
        actual[KEY + ["hit", "leader", "peer_excess"]], on=KEY, validate="many_to_one",
    )
    assert rows.groupby(["model", "date"]).size().eq(5).all()
    for (period, model), frame in rows.groupby(["period", "model"]):
        ranked = by_date(frame)
        record = {"period": period, "model": model, "dates": len(ranked),
                  "peer_hit_rate": ranked.hit.mean(),
                  "exact_winner_rate": ranked.leader.mean(),
                  "top_two_winner_rate": ranked.top_two_has_winner.mean(),
                  "mean_spearman": ranked.rank_correlation.mean(),
                  "mean_gap_to_winner_pp": 100 * ranked.gap_to_best.mean()}
        if model != LAGGARD:
            record.update(errors(frame))
        records.append(record)
    return pd.DataFrame(records)


def main():
    raw, labels, rows, dates = prepare()
    forecasts, banks = backtest(labels, rows)
    cases = scored_origins(forecasts, raw)
    years, blocks, schedules = summaries(cases)
    metrics = regression_and_ranking(banks, raw, dates)
    for name, frame in {"replacement_blocks": blocks, "replacement_years": years,
                        "replacement_schedules": schedules, "replacement_metrics": metrics}.items():
        frame.to_csv(WORK / f"{name}.csv", index=False, float_format="%.12g")
    print("Equal-year hit rates")
    print(blocks.pivot(index="model", columns="period", values="rate").round(4).to_string())
    print("Quarterly wins")
    print(schedules.pivot(index="model", columns="phase", values="wins").to_string())


if __name__ == "__main__":
    main()
