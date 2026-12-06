"""Reproduce the selected PLS evaluation from the prepared CSE snapshot."""

import json

import numpy as np
import pandas as pd

from src.backtest import selected_rows
from src.data import HERE, HORIZONS, KEY
from src.models import BANK, CHECK, LAGGARD, pipeline
from src.pls import CANDIDATE, COLUMNS, HORIZON, PLS, REPORTS, fit_pair, load_frames, training_window
from src.ranking_metrics import by_date, errors
from src.report import decision_schedules, disjoint_count

TUNED = "Core ridge · penalty 10"
FIRST = pd.Timestamp("2012-01-01")
MIDDLE = pd.Timestamp("2019-01-01")
BLOCKS = ("2012–2018", "2020–2022", "2023–2026")


def matched_outcomes(labels):
    dates = labels.date
    development = dates.lt(MIDDLE) & labels.matures.lt(MIDDLE)
    middle = dates.ge(MIDDLE) & dates.lt(CHECK) & labels.matures.lt(CHECK)
    recent = dates.ge(CHECK)
    scores = labels.loc[dates.ge(FIRST) & (development | middle | recent)].copy()
    scores["period"] = np.select(
        [scores.date.lt(MIDDLE), scores.date.lt(CHECK)], BLOCKS[:2], default=BLOCKS[2],
    )
    scores["year"] = scores.date.dt.year
    return scores[KEY + ["hit", "leader", "matures", "target_end", "peer_excess", "future_return", "period", "year"]]


def historical_scores(origins, labels):
    all_picks, predictions, input_choices = [], [], []
    for month, frame in origins.groupby(origins.date.dt.to_period("M")):
        cutoff = month.start_time
        train = training_window(labels, cutoff)
        if train.date.nunique() < 100:
            continue
        assert train.matures.max() < cutoff <= frame.date.min()
        assert frame.groupby("date").size().eq(5).all()
        full, selected, fields = fit_pair(train)
        ridge = pipeline(BANK, COLUMNS).set_params(ridge__alpha=10)
        ridge.fit(train, train.peer_excess)
        values = {PLS: full.predict(frame).ravel(),
                  CANDIDATE: selected.predict(frame).ravel(),
                  TUNED: ridge.predict(frame),
                  LAGGARD: -frame.return_60.to_numpy()}
        for name, scores in values.items():
            all_picks.append(selected_rows(frame, scores, name).assign(
                cutoff=cutoff, last_training_target=train.matures.max(),
            ))
            predictions.append(frame[KEY].assign(model=name, score=scores))
        input_choices.append({
            "cutoff": cutoff, "last_training_target": train.matures.max(),
            "training_dates": train.date.nunique(), "features": "|".join(fields),
        })
    return pd.concat(all_picks, ignore_index=True), pd.concat(predictions, ignore_index=True), pd.DataFrame(input_choices)


def evaluate(picks, all_scores, outcomes, calendar):
    matched = picks.merge(outcomes, on=KEY, validate="many_to_one")
    assert matched.groupby("date").model.nunique().eq(4).all()
    assert not matched.duplicated(["date", "model"]).any()
    years = matched.groupby(["period", "model", "year"], as_index=False).agg(
        dates=("date", "size"), hits=("hit", "sum"), rate=("hit", "mean"),
    )
    blocks = years.groupby(["period", "model"], as_index=False).agg(
        dates=("dates", "sum"), hits=("hits", "sum"), equal_year_hit_rate=("rate", "mean"),
    )
    origins = decision_schedules(picks.date, HORIZONS[HORIZON], calendar)
    schedule = origins.loc[origins.date.ge(MIDDLE)].merge(matched, on="date", validate="one_to_many")
    quarterly = schedule.groupby(["phase", "model"], as_index=False).agg(dates=("date", "size"), hits=("hit", "sum"))

    banks = all_scores.merge(outcomes, on=KEY, validate="many_to_one")
    measures = []
    for (period, model), frame in banks.groupby(["period", "model"]):
        ranked = by_date(frame)
        row = {"period": period, "model": model, "dates": len(ranked), "bank_predictions": len(frame),
               "peer_hit_rate": ranked.hit.mean(), "exact_winner_rate": ranked.leader.mean(),
               "top_two_winner_rate": ranked.top_two_has_winner.mean(), "mean_spearman": ranked.rank_correlation.mean(),
               "mean_gap_to_winner_pp": ranked.gap_to_best.mean() * 100,
               "realized_peer_excess_pp": ranked.peer_excess.mean() * 100}
        if model != LAGGARD:
            row.update(errors(frame))
        measures.append(row)
    for period, frame in banks.loc[banks.model.eq(CANDIDATE)].groupby("period"):
        measures.append({"period": period, "model": "Zero peer-excess forecast", "dates": frame.date.nunique(),
                         "bank_predictions": len(frame), **errors(frame.assign(score=0))})
    return matched, blocks, years, quarterly, pd.DataFrame(measures)


def main():
    past, labels = load_frames()
    picks, all_scores, choices = historical_scores(past.loc[past.date.ge(FIRST)], labels)
    outcomes = matched_outcomes(labels)
    calendar = pd.DatetimeIndex(pd.read_csv(HERE / "calendar.csv", parse_dates=["date"]).date)
    matched, blocks, years, quarterly, metrics = evaluate(picks, all_scores, outcomes, calendar)

    REPORTS.mkdir(parents=True, exist_ok=True)
    for name, frame in {"picks": matched, "periods": blocks, "years": years,
                        "quarterly": quarterly, "metrics": metrics, "training_inputs": choices}.items():
        frame.to_csv(REPORTS / f"{name}.csv", index=False, float_format="%.14g")
    recent = blocks.loc[blocks.period.eq(BLOCKS[-1])].set_index("model")
    phases = quarterly.pivot(index="phase", columns="model", values="hits")
    outcome = metrics.loc[metrics.period.eq(BLOCKS[-1]) & metrics.model.eq(CANDIDATE)].iloc[0]
    decision = {
        "model": CANDIDATE, "horizon": HORIZON, "benchmark": LAGGARD,
        "matched_dates": int(matched.date.nunique()),
        "recent_dates": int(recent.loc[CANDIDATE, "dates"]),
        "recent_hits": int(recent.loc[CANDIDATE, "hits"]),
        "recent_benchmark_hits": int(recent.loc[LAGGARD, "hits"]),
        "recent_equal_year_hit_rate": float(recent.loc[CANDIDATE, "equal_year_hit_rate"]),
        "recent_benchmark_equal_year_hit_rate": float(recent.loc[LAGGARD, "equal_year_hit_rate"]),
        "recent_exact_winner_rate": float(outcome.exact_winner_rate),
        "recent_top_two_winner_rate": float(outcome.top_two_winner_rate),
        "recent_mae_pp": float(outcome.mae_pp), "recent_rmse_pp": float(outcome.rmse_pp),
        "recent_nonoverlap": disjoint_count(matched.loc[matched.date.ge(CHECK)]),
        "quarterly_wins": int(phases[CANDIDATE].gt(phases[LAGGARD]).sum()),
        "quarterly_schedules": len(phases),
    }
    (REPORTS / "selection.json").write_text(json.dumps(decision, indent=2, allow_nan=False) + "\n")
    print(f"{CANDIDATE}: {decision['recent_hits']}/{decision['recent_dates']} recent hits; benchmark "
          f"{decision['recent_benchmark_hits']}/{decision['recent_dates']}.")


if __name__ == "__main__":
    main()
