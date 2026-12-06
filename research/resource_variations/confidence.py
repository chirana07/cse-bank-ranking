"""Compare transparent and calibrated abstention rules on matched CSE dates."""

import numpy as np
import pandas as pd

from research.long_horizon_validation.compare import MIDDLE, standard_logistic
from research.long_horizon_validation.split_adjusted import WORK as CALENDARS
from src.models import LAGGARD

from .compare import PAIR_120, RICH, WORK

PERCENTILES = (.25, .5, .75)
LOOKBACKS = (1, 2, 4)
CALIBRATION_FIELDS = ["score", "score_gap", "agree_with_laggard"]


def quantile_decisions(frame, years, q):
    decisions = []
    for cutoff, group in frame.groupby("cutoff"):
        earlier = frame.loc[frame.date.lt(cutoff) & frame.date.ge(cutoff - pd.DateOffset(years=years))]
        threshold = earlier.score_gap.quantile(q) if len(earlier) >= 60 else np.nan
        decisions.append(group[["date", "model", "cutoff"]].assign(
            threshold=threshold, confidence=group.score_gap, use=group.score_gap.ge(threshold),
            policy=f"{years}y gap q{int(q * 100)}",
        ))
    return pd.concat(decisions, ignore_index=True)


def calibrated_decisions(frame):
    enriched = frame.assign(agree_with_laggard=frame.symbol.eq(frame.laggard_symbol).astype(int))
    output = []
    for cutoff, group in enriched.groupby("cutoff"):
        history = enriched.loc[enriched.matures.lt(cutoff) & enriched.date.ge(cutoff - pd.DateOffset(years=5))]
        assert history.empty or history.matures.max() < cutoff
        chance = np.full(len(group), np.nan)
        climatology = np.nan
        if len(history) >= 100 and history.hit.nunique() == 2:
            clf = standard_logistic(c=.1)
            clf.fit(history[CALIBRATION_FIELDS], history.hit.astype(bool))
            chance = clf.predict_proba(group[CALIBRATION_FIELDS])[:, 1]
            climatology = history.hit.mean()
        output.append(group[["date", "model", "cutoff"]].assign(
            threshold=.60, confidence=chance, use=chance >= .60,
            historical_rate=climatology, policy="Calibration ≥60%",
        ))
    return pd.concat(output, ignore_index=True)


def summarize(rows, grouping):
    output = []
    for keys, block in rows.groupby(grouping):
        keys = keys if isinstance(keys, tuple) else (keys,)
        valid = block.loc[block.hit.notna()]
        retained = valid.loc[valid.use]
        opportunities = len(valid)
        use = len(retained)
        rule_rate = retained.groupby("year").laggard_hit.mean().mean()
        model_rate = retained.groupby("year").hit.mean().mean()
        output.append({
            **dict(zip(grouping, keys)), "scheduled_or_possible": len(block),
            "scorable": opportunities, "retained": use, "skipped_scorable": opportunities - use,
            "coverage": use / opportunities if opportunities else np.nan,
            "wins": int(retained.hit.sum()), "laggard_wins": int(retained.laggard_hit.sum()),
            "win_rate": model_rate, "laggard_rate": rule_rate, "lift": model_rate - rule_rate,
            "fallback_wins": int(retained.hit.sum() + valid.loc[~valid.use, "laggard_hit"].sum()),
        })
    return pd.DataFrame(output)


def choice(rows):
    oldest = rows.loc[rows.period.eq("2012–2018") & rows.coverage.ge(.30)].copy()
    return oldest.sort_values(["lift", "coverage"], ascending=False).drop_duplicates("model")


def main():
    forecast = pd.read_csv(WORK / "forecasts.csv", parse_dates=["date", "cutoff", "training_maturity"])
    data = pd.read_csv(WORK / "matched_picks.csv", parse_dates=["date", "matures", "target_end"])
    earlier = pd.read_csv(WORK / "ranking_blocks.csv").query("period == '2012–2018'")
    names = {RICH, LAGGARD, "5-session laggard"}
    winner = earlier.loc[~earlier.model.isin(names)].sort_values("rate", ascending=False).model.iloc[0]
    subjects = list(dict.fromkeys([RICH, PAIR_120, "Ridge + joint quant features", winner]))
    rule = data.loc[data.model.eq(LAGGARD), ["date", "symbol", "hit"]].rename(
        columns={"symbol": "laggard_symbol", "hit": "laggard_hit"},
    )
    labels = data[["date", "model", "hit", "matures", "period", "year"]].merge(
        rule, on="date", validate="many_to_one",
    )
    calendar = pd.read_csv(CALENDARS / "three_month_scheduled_origins.csv", parse_dates=["date", "calendar_target"])
    output = []
    for name, rows in forecast.loc[forecast.model.isin(subjects)].groupby("model"):
        labeled = rows.merge(labels, on=["date", "model"], how="left", validate="one_to_one")
        labeled["laggard_symbol"] = labeled.date.map(
            forecast.loc[forecast.model.eq(LAGGARD)].set_index("date").symbol,
        )
        output += [quantile_decisions(rows, n, q) for n in LOOKBACKS for q in PERCENTILES]
        output.append(calibrated_decisions(labeled))
    study = pd.concat(output, ignore_index=True).merge(labels, on=["date", "model"],
                                                     how="left", validate="many_to_one")
    paired = study.loc[study.hit.notna()].copy()
    assert not paired.duplicated(["date", "model", "policy"]).any()
    assert paired.groupby(["model", "policy"]).date.size().eq(2383).all()
    daily = summarize(paired, ["model", "policy", "period"])
    scheduled = calendar.merge(study, on="date", validate="one_to_many")
    scheduled = scheduled.loc[scheduled.date.ge(MIDDLE)]
    sparse = summarize(scheduled, ["model", "policy", "phase"])
    chosen = daily.merge(choice(daily)[["model", "policy"]], on=["model", "policy"], validate="many_to_one")
    calibrated = paired.loc[paired.historical_rate.notna()].copy()
    calibrated["brier"] = (calibrated.confidence - calibrated.hit.astype(float)).pow(2)
    calibrated["base_brier"] = (calibrated.historical_rate - calibrated.hit.astype(float)).pow(2)
    probability = calibrated.groupby(["model", "period"], as_index=False).agg(
        dates=("date", "size"), brier=("brier", "mean"), past_rate_brier=("base_brier", "mean"),
    )
    for name, table in {"filter_blocks": daily, "filter_choices": chosen, "filter_schedules": sparse,
                        "filter_predictions": study, "probability_check": probability}.items():
        table.to_csv(WORK / f"{name}.csv", index=False, float_format="%.14g")

    print("Earlier-data choices:")
    print(chosen.round(4).to_string(index=False))
    print("Highest recent retained win rate with at least 30% coverage:")
    print(daily.loc[daily.period.eq("2023–2026") & daily.coverage.ge(.30)]
          .nlargest(8, "win_rate").round(4).to_string(index=False))
    print("Calibration vs using prior win rate:")
    print(probability.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
