"""Compare pairs, time-series and risk features on the existing CSE task."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline

from research.long_horizon_validation.compare import EARLY, MIDDLE, rolling_history
from research.long_horizon_validation.split_adjusted import WORK as CALENDARS
from research.three_month_improvement.run import EXTRA, RICH, WORK as PREVIOUS, trailing_expansion
from src.backtest import load_cases
from src.data import FEATURES, HERE, KEY, inputs
from src.models import BANK, FULL, LAGGARD, SHORT_LAGGARD, TREE, pipeline

from .features import FAMILIES, WINDOWS, extra_features

WORK = Path(__file__).resolve().parent
BASIC = [*FEATURES, *EXTRA]
PAIR_COLS = {f"{kind}{n}": [f"{kind}{n}_mean", f"{kind}{n}_std"]
             for kind in ("ratio", "hedge") for n in WINDOWS}
QUANT = [*PAIR_COLS["hedge120"], *(item for fields in FAMILIES.values() for item in fields)]
PAIR_120 = "Ridge + OLS spreads (120 sessions)"
RISK = "Richer ridge divided by forecast volatility"
TREE_QUANT = "Shallow tree + joint quant features"


def predictions(block, score, name, cutoff, history):
    table = block[KEY].assign(score=np.asarray(score), trailing=block.return_60)
    keys = ["date", "score", "symbol"]
    directions = [True, False, True]
    if name == TREE_QUANT:
        keys.insert(2, "trailing")
        directions.insert(2, True)
    table = table.sort_values(keys, ascending=directions)
    order = table.groupby("date").cumcount()
    first = table.loc[order.eq(0)].set_index("date").drop(columns="trailing")
    second = table.loc[order.eq(1)].set_index("date")
    return first.assign(
        score_gap=first.score - second.score, model=name, cutoff=cutoff,
        training_maturity=history.matures.max(),
    ).reset_index()


def ridge_score(train, block, columns, bank=True, alpha=100):
    ridge = pipeline(BANK if bank else FULL, columns)
    if alpha != 100:
        ridge.set_params(ridge__alpha=alpha)
    ridge.fit(train, train.peer_excess)
    return ridge.predict(block)


def history_window(history, cutoff, years):
    selected = history.loc[history.date.ge(cutoff - pd.DateOffset(years=years))]
    return selected if selected.date.nunique() >= 60 else history


def fit_candidates(past, labels):
    forecasts = []
    rows = past.loc[past.date.ge(EARLY)].sort_values(KEY)
    for month, block in rows.groupby(rows.date.dt.to_period("M")):
        cutoff = month.start_time
        history = labels.loc[labels.matures.lt(cutoff)]
        train = rolling_history(history, cutoff)
        assert train.matures.max() < cutoff <= block.date.min()
        assert block.groupby("date").size().eq(5).all()
        rich = ridge_score(train, block, BASIC)
        scores = {RICH: (rich, train),
                  LAGGARD: (-block.return_60.to_numpy(), train),
                  SHORT_LAGGARD: (-block.return_5.fillna(np.inf).to_numpy(), train)}
        for prefix, columns in PAIR_COLS.items():
            name = "OLS spreads" if prefix.startswith("hedge") else "log-price ratios"
            days = prefix.removeprefix("hedge").removeprefix("ratio")
            raw = -block[columns[0]]
            complete = raw.notna().groupby(block.date).transform("all")
            scores[f"Reversal rule · {name} ({days} sessions)"] = (raw.where(complete, -block.return_60), train)
            scores[f"Ridge + {name} ({days} sessions)"] = (ridge_score(train, block, [*BASIC, *columns]), train)
        for group, columns in FAMILIES.items():
            scores[f"Ridge + {group}"] = (ridge_score(train, block, [*BASIC, *columns]), train)
        joint = [*BASIC, *QUANT]
        scores["Ridge + joint quant features"] = (ridge_score(train, block, joint), train)
        scores["Joint ridge without bank identity"] = (ridge_score(train, block, joint, bank=False), train)
        for length in (3, 8):
            fit = history_window(history, cutoff, length)
            scores[f"Joint ridge with {length}-year history"] = (ridge_score(fit, block, joint), fit)
        for strength in (25, 400):
            scores[f"Joint ridge with penalty {strength}"] = (ridge_score(train, block, joint, alpha=strength), train)
        elastic = make_pipeline(pipeline(BANK, joint).steps[0][1], ElasticNet(
            alpha=.005, l1_ratio=.25, max_iter=4000,
        ))
        elastic.fit(train, train.peer_excess)
        scores["Elastic net + joint quant features"] = (elastic.predict(block), train)
        tree = pipeline(TREE, joint)
        tree.fit(train, train.hit)
        scores[TREE_QUANT] = (tree.predict_proba(block)[:, 1], train)
        risk = block.garch_sd.fillna(train.garch_sd.median()).clip(lower=.0001)
        scores[RISK] = (rich / risk.to_numpy(), train)
        for name, (score, used) in scores.items():
            forecasts.append(predictions(block, score, name, cutoff, used))
    return pd.concat(forecasts, ignore_index=True).sort_values(["date", "model"])


def scored_origins(forecasts, labels):
    old = pd.read_csv(PREVIOUS / "predictions.csv", parse_dates=["date"])
    saved = old.loc[old.model.eq(RICH), [*KEY, "score", "year", "period"]].copy()
    current = forecasts.loc[forecasts.model.eq(RICH)].merge(saved, on=KEY, validate="one_to_one")
    np.testing.assert_allclose(current.score_x, current.score_y, atol=1e-11, rtol=1e-10)
    assert len(current) == len(saved) == 2383
    status = saved[["date", "year", "period"]].drop_duplicates("date")
    status["period"] = status.period.replace("2019–2022", "2020–2022")
    cases = forecasts.merge(status, on="date", validate="many_to_one")
    future = labels[KEY + ["hit", "peer_excess", "matures", "target_end"]]
    cases = cases.merge(future, on=KEY, validate="many_to_one")
    assert cases.groupby("model").date.size().eq(2383).all()
    assert cases.training_maturity.lt(cases.cutoff).all()
    references = cases.loc[cases.model.eq(RICH), ["date", "hit"]].rename(columns={"hit": "incumbent_hit"})
    cases = cases.merge(references, on="date", validate="many_to_one")
    cases["gained"] = cases.hit & ~cases.incumbent_hit
    cases["lost"] = ~cases.hit & cases.incumbent_hit
    return cases


def summaries(cases):
    yearly = cases.groupby(["period", "year", "model"], as_index=False).agg(
        dates=("date", "size"), wins=("hit", "sum"), win_rate=("hit", "mean"),
        mean_excess=("peer_excess", "mean"), gained=("gained", "sum"), lost=("lost", "sum"),
    )
    blocks = yearly.groupby(["period", "model"], as_index=False).agg(
        dates=("dates", "sum"), wins=("wins", "sum"), rate=("win_rate", "mean"),
        excess=("mean_excess", "mean"), gained=("gained", "sum"), lost=("lost", "sum"),
    )
    schedule = pd.read_csv(CALENDARS / "three_month_scheduled_origins.csv", parse_dates=["date", "calendar_target"])
    for _, phase in schedule.groupby("phase"):
        assert (phase.date.to_numpy()[1:] >= phase.calendar_target.to_numpy()[:-1]).all()
    schedule = schedule.merge(cases, on="date", validate="one_to_many")
    later = schedule.loc[schedule.date.ge(MIDDLE)]
    schedule_scores = later.groupby(["phase", "model"], as_index=False).agg(
        dates=("date", "size"), wins=("hit", "sum"), gained=("gained", "sum"), lost=("lost", "sum"),
    )
    return yearly, blocks, schedule_scores


def candidate_summary(blocks, schedule):
    matrix = blocks.pivot(index="model", columns="period", values="rate")
    candidates = matrix.drop(index=[RICH, LAGGARD, SHORT_LAGGARD])
    earlier = candidates["2012–2018"].idxmax()
    later = candidates["2023–2026"].idxmax()
    all_periods = candidates.gt(matrix.loc[RICH], axis=1).all(axis=1)
    phased = schedule.assign(win=schedule.gained.gt(schedule.lost)).groupby("model").win.sum()
    contenders = all_periods.loc[all_periods].index.intersection(phased.loc[phased.ge(2)].index)
    print(matrix.sort_values("2023–2026", ascending=False).round(4).to_string(), flush=True)
    print("Selected on earliest block:", earlier, flush=True)
    print("Highest observed in recent block:", later, flush=True)
    print("Passes the matched daily and schedule checks:", list(contenders), flush=True)
    return earlier, later


def main():
    labels = load_cases("3 months")
    past = pd.read_csv(HERE / "engineered_features.csv", parse_dates=["date"])
    prices, volume, _, _, bad, _ = inputs()
    expansion = trailing_expansion(prices, volume, bad).merge(extra_features(prices, bad), on=KEY, validate="one_to_one")
    forecasts = fit_candidates(past.merge(expansion, on=KEY, validate="one_to_one"),
                               labels.merge(expansion, on=KEY, validate="one_to_one"))
    cases = scored_origins(forecasts, labels)
    years, blocks, schedule = summaries(cases)
    candidate_summary(blocks, schedule)
    for name, content in {"forecasts": forecasts, "matched_picks": cases, "ranking_years": years,
                          "ranking_blocks": blocks, "ranking_schedules": schedule}.items():
        content.to_csv(WORK / f"{name}.csv", index=False, float_format="%.14g")


if __name__ == "__main__":
    main()
