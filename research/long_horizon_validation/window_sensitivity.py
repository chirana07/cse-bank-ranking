"""Check nearby training-window lengths without changing the five-year candidate."""

import pandas as pd

from src.backtest import load_cases, selected_rows
from src.data import FEATURES, KEY
from src.models import BANK, LAGGARD, pipeline

from .compare import WORK, pair_with_laggard, metrics


def run():
    saved = pd.read_csv(WORK / "three_month_predictions.csv", parse_dates=["date", "matures"])
    existing = saved.loc[saved.model.eq(LAGGARD)]
    labels = load_cases("3 months")
    target_columns = [*KEY, "hit", "peer_excess"]
    decisions = labels.loc[labels.date.isin(existing.date)]
    result = []
    for years in (4, 6):
        tag = f"{years}-year one-hot ridge"
        for month, block in decisions.groupby(decisions.date.dt.to_period("M")):
            cutoff = month.start_time
            all_past = labels.loc[labels.matures.lt(cutoff)]
            recent = all_past.loc[all_past.date.ge(cutoff - pd.DateOffset(years=years))]
            train = recent if recent.date.nunique() >= 60 else all_past
            model = pipeline(BANK, FEATURES)
            model.fit(train, train.peer_excess)
            selected = selected_rows(block, model.predict(block), tag)
            result.append(selected.merge(block[target_columns], on=KEY, validate="one_to_one"))
    candidates = pd.concat(result).merge(existing[["date", "period", "year"]], on="date", validate="many_to_one")
    rules = existing[["date", "period", "year", "model", "symbol", "hit", "peer_excess"]]
    paired = pair_with_laggard(pd.concat([rules, candidates], ignore_index=True))
    annual = metrics(paired, ["period", "year", "model"])
    cohort = annual.groupby(["period", "model"], as_index=False).agg(
        dates=("dates", "sum"), wins=("wins", "sum"), equal_year_win=("rate", "mean"),
    )
    schedule = pd.read_csv(WORK / "three_month_scheduled_origins.csv", parse_dates=["date"])
    selected = schedule.merge(paired, on="date", validate="one_to_many")
    sparse = metrics(selected, ["period", "phase", "model"])
    cohort.to_csv(WORK / "rolling_window_sensitivity.csv", index=False, float_format="%.12g")
    sparse.to_csv(WORK / "rolling_window_schedule_sensitivity.csv", index=False, float_format="%.12g")
    print(cohort.pivot(index="model", columns="period", values="equal_year_win").round(4).to_string())


if __name__ == "__main__":
    run()
