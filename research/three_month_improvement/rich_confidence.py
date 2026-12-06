"""Apply the frozen confidence policy to the richer three-month ridge."""

import numpy as np
import pandas as pd

from research.long_horizon_validation.compare import EARLY, MIDDLE, LATER, rolling_history
from research.long_horizon_validation.split_adjusted import WORK as PRIOR
from src.backtest import load_cases
from src.data import FEATURES, HERE, KEY, inputs
from src.models import BANK, LAGGARD, pipeline

from .run import EXTRA, RICH, WORK, selection_coverage, trailing_expansion

REPORTS = WORK / "rich_confidence"


def scores(past, labels):
    forecasts = []
    rows = past.loc[past.date.ge(EARLY)].sort_values(KEY)
    for month, block in rows.groupby(rows.date.dt.to_period("M")):
        cutoff = month.start_time
        train = rolling_history(labels.loc[labels.matures.lt(cutoff)], cutoff)
        latest = train.matures.max()
        assert latest < cutoff <= block.date.min()
        assert block.groupby("date").size().eq(5).all()
        ridge = pipeline(BANK, [*FEATURES, *EXTRA])
        ridge.fit(train, train.peer_excess)
        estimates = block[KEY].assign(score=ridge.predict(block))
        estimates = estimates.sort_values(["date", "score", "symbol"], ascending=[True, False, True])
        order = estimates.groupby("date").cumcount()
        first = estimates.loc[order.eq(0)].set_index("date")
        second = estimates.loc[order.eq(1)].set_index("date")
        forecasts.append(first.assign(
            score_gap=first.score - second.score, second_bank=second.symbol, cutoff=cutoff,
            latest_training_maturity=latest, training_dates=train.date.nunique(),
        ).reset_index())
    return pd.concat(forecasts, ignore_index=True).sort_values("date")


def scored_cohort(board):
    saved = pd.read_csv(WORK / "predictions.csv", parse_dates=["date", "matures", "target_end"])
    model = saved.loc[saved.model.eq(RICH), [*KEY, "score", "hit", "matures", "target_end", "period", "year"]]
    rule = saved.loc[saved.model.eq(LAGGARD), ["date", "symbol", "hit"]].rename(
        columns={"symbol": "laggard_symbol", "hit": "laggard_hit"},
    )
    paired = board.merge(model, on=KEY, validate="one_to_one", suffixes=("", "_saved"))
    assert len(paired) == len(model) == 2383
    np.testing.assert_allclose(paired.score, paired.score_saved, rtol=1e-10, atol=1e-11)
    paired = paired.merge(rule, on="date", validate="one_to_one").drop(columns="score_saved")
    assert len(paired) == len(rule)
    paired["added_win"] = paired.hit & ~paired.laggard_hit
    paired["lost_win"] = ~paired.hit & paired.laggard_hit
    return paired


def summarize(rows, fields):
    results = []
    for keys, block in rows.groupby(fields):
        keys = keys if isinstance(keys, tuple) else (keys,)
        observed = block.loc[block.hit.notna()]
        selected = observed.loc[observed.use]
        attempts = block.loc[block.use]
        entry = dict(zip(fields, keys))
        entry.update(
            opportunities=len(block), taken=len(attempts), skipped=int((~block.use).sum()),
            threshold_unavailable=int(block.gap_threshold.isna().sum()),
            scorable=len(observed), retained_scorable=len(selected), skipped_scorable=int((~observed.use).sum()),
            retained_unscorable=len(attempts) - len(selected),
            retention=len(selected) / len(observed) if len(observed) else np.nan,
            model_wins=int(selected.hit.sum()), laggard_wins=int(selected.laggard_hit.sum()),
            model_rate=selected.hit.mean(), laggard_rate=selected.laggard_hit.mean(),
            model_equal_year=selected.groupby("year").hit.mean().mean(),
            laggard_equal_year=selected.groupby("year").laggard_hit.mean().mean(),
            model_full_wins=int(observed.hit.sum()), laggard_full_wins=int(observed.laggard_hit.sum()),
            years_retained=selected.year.nunique(),
        )
        results.append(entry)
    return pd.DataFrame(results)


def consecutive_positions(board):
    """Take the first eligible pick after the previous three-month window ends."""
    dates = []
    eligible_again = pd.Timestamp.min
    for origin in board.loc[board.use, "date"]:
        if origin >= eligible_again:
            dates.append(origin)
            eligible_again = origin + pd.DateOffset(months=3)
    positions = board.loc[board.date.isin(dates)].copy()
    positions["calendar_target"] = positions.date + pd.DateOffset(months=3)
    assert (positions.date.to_numpy()[1:] >= positions.calendar_target.to_numpy()[:-1]).all()
    return positions


def build():
    labels = load_cases("3 months")
    past = pd.read_csv(HERE / "engineered_features.csv", parse_dates=["date"])
    prices, volume, _, _, concerns, _ = inputs()
    new_fields = trailing_expansion(prices, volume, concerns)
    history = labels.merge(new_fields, on=KEY, validate="one_to_one")
    origin = past.merge(new_fields, on=KEY, validate="one_to_one")
    board = selection_coverage(scores(origin, history))
    paired = scored_cohort(board)
    schedule = pd.read_csv(PRIOR / "three_month_scheduled_origins.csv", parse_dates=["date", "calendar_target"])
    for _, phase in schedule.groupby("phase"):
        assert (phase.date.to_numpy()[1:] >= phase.calendar_target.to_numpy()[:-1]).all()
    # Add outcome information separately, after the forecasts and filtering decisions exist.
    scored_fields = ["date", "target_end", "hit", "laggard_symbol", "laggard_hit"]
    schedule = schedule.merge(board, on="date", validate="one_to_one")
    schedule = schedule.merge(paired[scored_fields], on="date", how="left", validate="one_to_one")
    assert schedule.hit.notna().eq(schedule.status.eq("Scored")).all()
    schedule["period"] = np.select([schedule.date.lt(MIDDLE), schedule.date.lt(LATER)],
                                   ["2012–2018", "2020–2022"], default="2023–2026")
    schedule["year"] = schedule.date.dt.year
    daily = paired.assign(period=paired.period.replace({"2019–2022": "2020–2022"}))
    overall = board.assign(period=np.select([board.date.lt(MIDDLE), board.date.lt(LATER)],
                                            ["2012–2018", "2020–2022"], default="2023–2026"))
    overall = overall.merge(paired[scored_fields], on="date", how="left", validate="one_to_one")
    overall["year"] = overall.date.dt.year
    positions = consecutive_positions(overall)
    outputs = {
        "daily_scored": daily, "forecast_origins": overall, "scheduled_origins": schedule,
        "daily_by_period": summarize(daily, ["period"]),
        "daily_by_year": summarize(daily, ["year"]),
        "coverage_all_origins": summarize(overall, ["period"]),
        "scheduled_by_period": summarize(schedule, ["period", "phase"]),
        "scheduled_later": summarize(schedule.loc[schedule.date.ge(MIDDLE)], ["phase"]),
        "confidence_triggered_origins": positions,
        "confidence_triggered_periods": summarize(positions, ["period"]),
    }
    REPORTS.mkdir(exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(REPORTS / f"{name}.csv", index=False, float_format="%.14g")
    for name in ("daily_by_period", "daily_by_year", "coverage_all_origins", "scheduled_by_period", "scheduled_later", "confidence_triggered_periods"):
        print(name, outputs[name].round(4).to_string(index=False), sep="\n")


if __name__ == "__main__":
    build()
