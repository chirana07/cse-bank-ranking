"""Walk-forward checks for long horizons using the saved extended CSE archive."""

import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.backtest import load_cases, selected_rows, stem
from src.data import FEATURES, HERE, KEY
from src.models import BANK, FULL, LAGGARD, QUARTILE, SHORT_LAGGARD, fit, pipeline, rules
from src.report import decision_schedules

from .split_adjusted import WORK, annual_cases

EARLY = pd.Timestamp("2012-01-01")
MIDDLE = pd.Timestamp("2019-01-01")
LATER = pd.Timestamp("2023-01-01")
LEGACY = "Original ridge with bank identity, 2017 onward"
BANK_ONLY = "Historical mean return by bank"
CONSTANT = "Always pick NTB (hindsight diagnostic)"
WEIGHTED = "Calendar-balanced ridge"
ANNUAL_BANK = "Ridge with bank identity, expanding"
ANNUAL_WEIGHTED = "Calendar-balanced ridge with bank identity"
LOGIT = "Logistic regression on same-day feature ranks"
PAIR = "Pairwise logistic ranking"
INTERACTION = "Ridge with market trend interactions"
BLEND = "65% laggard rank + 35% logistic rank"
OVERRIDE = "Logistic switch between the two laggards"
ROLLING = "Ridge, trailing five years"
ROLLING_BANK = "Ridge with bank identity, trailing five years"
FOLLOW_UP = [ANNUAL_BANK, ROLLING, ROLLING_BANK]
FEATURE_SET = ["return_5", "return_20", "return_60", "return_120",
               "trend_change", "drawdown_60", "volatility_60", "relative_volume"]
PAIR_SET = ["return_5", "return_20", "return_60", "return_120",
            "trend_change", "drawdown_60", "volatility_60", "relative_volume"]
TRIALS = {
    3: [FULL, WEIGHTED, LOGIT, PAIR, INTERACTION, BLEND, OVERRIDE],
    12: [FULL, WEIGHTED, ANNUAL_BANK, ANNUAL_WEIGHTED, LOGIT],
}
RULES = [LAGGARD, QUARTILE, SHORT_LAGGARD, BANK_ONLY]


def date_count(frame):
    dates = frame[["date", "matures"]].drop_duplicates().sort_values("matures")
    endpoint = pd.Timestamp.min
    count = 0
    for date, mature in dates.itertuples(index=False):
        if date >= endpoint:
            count += 1
            endpoint = mature
    return count


def standard_logistic(c=.1):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=c, max_iter=600))


def calendar_weights(frame, months):
    period = frame.date.dt.to_period("Q" if months == 3 else "Y")
    sample_weight = 1 / frame.groupby(period).date.transform("size").to_numpy()
    return sample_weight / sample_weight.mean()


def ranks(frame):
    return frame.groupby("date")[FEATURE_SET].rank(pct=True)


def contextual(frame):
    centered_rank = frame.rank_60 - .6
    group = frame.groupby("date").return_60
    spread = group.transform("max") - group.transform("min")
    return frame.assign(rank_sector_trend=centered_rank * frame.peer_return_60,
                        rank_sector_dispersion=centered_rank * spread)


def logistic_scores(train, block, weights):
    learner = standard_logistic()
    learner.fit(ranks(train), train.hit, logisticregression__sample_weight=weights)
    return learner.predict_proba(ranks(block))[:, 1]


def pairwise(train, block, weights):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    values = imputer.fit_transform(train[PAIR_SET]).reshape(-1, 5, len(PAIR_SET))
    future = train.peer_excess.to_numpy().reshape(-1, 5)
    i, j = np.triu_indices(5, 1)
    rows = (values[:, i] - values[:, j]).reshape(-1, len(PAIR_SET))
    delta = (future[:, i] - future[:, j]).ravel()
    keep = np.abs(delta) > 1e-10
    pair_weights = np.repeat(weights[::5], len(i))[keep]
    rows = rows[keep]
    win = delta[keep] > 0
    learner = make_pipeline(StandardScaler(with_mean=False),
                            LogisticRegression(C=.1, fit_intercept=False, max_iter=600))
    learner.fit(np.r_[rows, -rows], np.r_[win, ~win],
                logisticregression__sample_weight=np.r_[pair_weights, pair_weights])
    return learner.decision_function(imputer.transform(block[PAIR_SET]))


def laggard_pair(frame):
    pairs = frame.sort_values(["date", "return_60", "symbol"]).groupby("date").head(2)
    return pairs.iloc[::2].set_index("date"), pairs.iloc[1::2].set_index("date")


def override(train, block):
    first, second = laggard_pair(train)
    different = first.hit.ne(second.hit)
    labels = second.loc[different, "hit"]
    result = -block.return_60.to_numpy(copy=True)
    if labels.nunique() < 2:
        return result
    mdl = standard_logistic(c=.15)
    diffs = second[FEATURE_SET] - first[FEATURE_SET]
    mdl.fit(diffs.loc[different], labels)
    first, second = laggard_pair(block)
    choose = mdl.predict_proba(second[FEATURE_SET] - first[FEATURE_SET])[:, 1] >= .60
    picked = pd.MultiIndex.from_frame(second.loc[choose].reset_index()[KEY])
    # Prices are positive, so every unmodified negative-return score is below 1.
    # A fixed promotion score is independent of later observations in the month.
    result[pd.MultiIndex.from_frame(block[KEY]).isin(picked)] = 1.0
    return result


def rolling_history(train, cutoff):
    recent = train.loc[train.date.ge(cutoff - pd.DateOffset(years=5))]
    return recent if recent.date.nunique() >= 60 else train


def model_scores(train, block, cutoff, months):
    weights = calendar_weights(train, months)
    rates = train.peer_excess.mul(weights).groupby(train.symbol).sum() / pd.Series(
        weights, index=train.index,
    ).groupby(train.symbol).sum()
    result = {
        **rules(train, block),
        FULL: fit(FULL, train, cutoff).predict(block),
        LOGIT: logistic_scores(train, block, weights),
        BANK_ONLY: block.symbol.map(rates).to_numpy(),
    }
    balanced = pipeline(FULL, FEATURES)
    balanced.fit(train, train.peer_excess, ridge__sample_weight=weights)
    result[WEIGHTED] = balanced.predict(block)
    if months == 3:
        rich = [*FEATURES, "rank_sector_trend", "rank_sector_dispersion"]
        ridge = pipeline(FULL, rich)
        ridge.fit(contextual(train), train.peer_excess, ridge__sample_weight=weights)
        result[INTERACTION] = ridge.predict(contextual(block))
        result[PAIR] = pairwise(train, block, weights)
        comparisons = pd.DataFrame({"date": block.date, "laggard": result[LAGGARD], "logit": result[LOGIT]})
        ordinal = comparisons.groupby("date")[["laggard", "logit"]].rank()
        result[BLEND] = .65 * ordinal.laggard + .35 * ordinal.logit
        result[OVERRIDE] = override(train, block)
        expanding_bank = pipeline(BANK, FEATURES)
        expanding_bank.fit(train, train.peer_excess)
        result[ANNUAL_BANK] = expanding_bank.predict(block)
        recent = rolling_history(train, cutoff)
        for name, specification in [(ROLLING, FULL), (ROLLING_BANK, BANK)]:
            mdl = pipeline(specification, FEATURES)
            mdl.fit(recent, recent.peer_excess)
            result[name] = mdl.predict(block)
    else:
        for name, options in [(ANNUAL_BANK, {}), (ANNUAL_WEIGHTED, {"ridge__sample_weight": weights})]:
            model = pipeline(BANK, FEATURES)
            model.fit(train, train.peer_excess, **options)
            result[name] = model.predict(block)
        result[CONSTANT] = block.symbol.eq("NTB.N0000").astype(int)
    return result


def backtest(features, labels, months):
    eval_rows = features.loc[features.date.ge(EARLY)]
    labels = labels.sort_values(KEY).reset_index(drop=True)
    assert labels.groupby("date").size().eq(5).all()
    output = []
    ready = False
    for month, block in eval_rows.groupby(eval_rows.date.dt.to_period("M")):
        cutoff = month.start_time
        train = labels.loc[labels.matures.lt(cutoff)]
        if not ready:
            ready = train.date.nunique() >= 100 and date_count(train) >= (3 if months == 3 else 2)
            if not ready:
                continue
        assert train.matures.max() < cutoff <= block.date.min()
        assert block.groupby("date").size().eq(5).all()
        predictions = model_scores(train, block, cutoff, months)
        original_training = train.loc[train.date.dt.year.ge(2017)]
        if original_training.date.nunique() >= 60 and cutoff >= pd.Timestamp("2020-01-01"):
            predictions[LEGACY] = fit(BANK, train, cutoff).predict(block)
        for name, scores in predictions.items():
            used = original_training if name == LEGACY else train
            if name in (ROLLING, ROLLING_BANK):
                used = rolling_history(train, cutoff)
            output.append(selected_rows(block, scores, name).assign(
                training_origins=used.date.nunique(), latest_training_maturity=used.matures.max(), cutoff=cutoff,
            ))
    table = pd.concat(output, ignore_index=True).sort_values(["date", "model"])
    label_fields = [*KEY, "target_end", "matures", "hit", "peer_excess", "future_return"]
    return table.merge(labels[label_fields], on=KEY, how="left", validate="many_to_one")


def without_crossing_blocks(raw):
    valid = raw.hit.notna()
    development = raw.date.lt(MIDDLE) & raw.matures.lt(MIDDLE)
    middle = raw.date.ge(MIDDLE) & raw.date.lt(LATER) & raw.matures.lt(LATER)
    recent = raw.date.ge(LATER)
    cases = raw.loc[valid & (development | middle | recent)].copy()
    cases["period"] = np.select([cases.date.lt(MIDDLE), cases.date.lt(LATER)],
                                ["2012–2018", "2019–2022"], default="2023–2026")
    return cases


def fixed_blocks(raw, months):
    eligible = raw.loc[raw.hit.notna()].copy()
    if months == 3:
        return without_crossing_blocks(eligible)
    pre = eligible.date.lt(LATER) & eligible.matures.lt(LATER)
    recent = eligible.date.ge(LATER)
    eligible = eligible.loc[pre | recent].copy()
    eligible["period"] = np.where(eligible.date.lt(LATER), "Before 2023", "From 2023")
    return eligible


def metrics(data, fields):
    return data.groupby(fields, as_index=False).agg(
        dates=("date", "size"), wins=("hit", "sum"), rate=("hit", "mean"),
        avg_excess_return=("peer_excess", "mean"), gained=("added_win", "sum"),
        lost=("lost_win", "sum"), changed_picks=("changed_pick", "sum"),
    )


def pair_with_laggard(rows):
    base = rows.loc[rows.model.eq(LAGGARD), ["date", "symbol", "hit"]].rename(
        columns={"symbol": "laggard_symbol", "hit": "laggard_hit"},
    )
    paired = rows.merge(base, on="date", validate="many_to_one")
    paired["hit"] = paired.hit.astype(bool)
    paired["laggard_hit"] = paired.laggard_hit.astype(bool)
    paired["added_win"] = paired.hit & ~paired.laggard_hit
    paired["lost_win"] = ~paired.hit & paired.laggard_hit
    paired["changed_pick"] = paired.symbol.ne(paired.laggard_symbol)
    return paired


def schedule_results(raw, scored, audit, months, calendar):
    origin_dates = decision_schedules(raw.date, pd.DateOffset(months=months), calendar)
    origin_dates["calendar_target"] = origin_dates.date + pd.DateOffset(months=months)
    origin_dates = origin_dates.merge(audit[["date", "status"]], on="date", how="left", validate="one_to_one")
    origin_dates["status"] = origin_dates.status.fillna("Target beyond snapshot")
    selected = origin_dates.merge(scored, on="date", how="inner", validate="one_to_many")
    is_scored = origin_dates.date.isin(selected.date)
    origin_dates["status"] = np.select(
        [is_scored, origin_dates.date.isin(raw.loc[raw.hit.notna(), "date"])],
        ["Scored", "Outcome crosses a comparison boundary"],
        default=origin_dates.status.where(origin_dates.status.ne("Scorable"), "Feature or outcome unavailable"),
    )
    for _, schedule in origin_dates.groupby("phase"):
        start = schedule.date.iloc[1:].to_numpy()
        previous_end = schedule.calendar_target.iloc[:-1].to_numpy()
        assert (start >= previous_end).all()
    return origin_dates, selected


def summarize(raw, labels, audit, months, calendar, cohort):
    matched = fixed_blocks(raw, months)
    assert not matched.duplicated(["date", "model"]).any()
    assert matched.latest_training_maturity.lt(matched.cutoff).all()
    assert matched.cutoff.le(matched.date).all()
    core = matched.loc[matched.model.ne(LEGACY)]
    assert core.groupby("date").model.nunique().nunique() == 1
    paired = pair_with_laggard(matched)
    paired["year"] = paired.date.dt.year
    years = metrics(paired, ["period", "model", "year"])
    grouped = years.groupby(["period", "model"], as_index=False).agg(
        dates=("dates", "sum"), wins=("wins", "sum"), macro_hit=("rate", "mean"),
        mean_excess=("avg_excess_return", "mean"), added_wins=("gained", "sum"),
        lost_wins=("lost", "sum"), changed_picks=("changed_picks", "sum"), years=("year", "nunique"),
    )
    # Recompute the reference on precisely the dates used by each model, including the older reference.
    paired["laggard_hit"] = paired.laggard_hit.astype(float)
    used_reference = paired.groupby(["period", "model", "year"], as_index=False).laggard_hit.mean()
    used_reference = used_reference.groupby(["period", "model"], as_index=False).laggard_hit.mean()
    grouped = grouped.merge(used_reference, on=["period", "model"], validate="one_to_one")
    grouped["lift"] = grouped.macro_hit - grouped.laggard_hit
    origins, schedules = schedule_results(raw, paired, audit, months, calendar)
    scheduled_scores = metrics(schedules, ["period", "phase", "model"])
    later = schedules if months == 12 else schedules.loc[schedules.date.ge(MIDDLE)]
    scheduled_combined = metrics(later, ["phase", "model"])
    details = {
        "first_model_origin": raw.date.min().strftime("%Y-%m-%d"),
        "first_scored_origin": paired.date.min().strftime("%Y-%m-%d"),
        "all_clean_label_dates": labels.date.nunique(),
        "maximum_non_overlapping_labels": date_count(labels),
        "matched_forecast_dates": paired.date.nunique(),
        "maximum_non_overlapping_test_periods": date_count(paired),
        "scheduled_attempts": len(origins),
        "scheduled_scored": int(origins.status.eq("Scored").sum()),
        "periods": {period: {"origins": block.date.nunique(), "non_overlapping": date_count(block)}
                    for period, block in paired.groupby("period")},
    }

    if months == 3:
        dev = grouped.loc[grouped.period.eq("2012–2018") & grouped.model.isin(TRIALS[3])]
        champion = dev.sort_values(["macro_hit", "model"], ascending=[False, True]).model.iloc[0]
        consistent = []
        for name in [*TRIALS[3], *FOLLOW_UP]:
            per = grouped.loc[grouped.model.eq(name)]
            sched = scheduled_combined.loc[scheduled_combined.model.eq(name)]
            if len(per) == 3 and per.lift.gt(0).all() and sched.gained.gt(sched.lost).sum() >= 2:
                consistent.append(name)
        details.update(
            challenger_by_development=champion,
            passed_consistency=[name for name in consistent if name in TRIALS[3]],
            follow_up_passed_consistency=[name for name in consistent if name in FOLLOW_UP],
        )

    for suffix, table in {
        "predictions": paired, "years": years, "blocks": grouped, "scheduled_origins": origins,
        "scheduled_picks": schedules, "scheduled_scores": scheduled_scores,
        "schedule_comparison": scheduled_combined,
    }.items():
        table.to_csv(WORK / f"{cohort}_{suffix}.csv", index=False, float_format="%.12g")

    print(cohort, json.dumps(details, ensure_ascii=False), flush=True)
    print(grouped.pivot(index="model", columns="period", values="macro_hit").round(4).to_string(), flush=True)
    return details


def main():
    past = pd.read_csv(HERE / "engineered_features.csv", parse_dates=["date"])
    calendar = pd.DatetimeIndex(pd.read_csv(HERE / "calendar.csv", parse_dates=["date"]).date)
    reports = {}
    for months, cohort in [(3, "three_month"), (12, "annual")]:
        horizon = f"{months} months"
        original = load_cases(horizon)
        audit = pd.read_csv(HERE / (stem(horizon) + "_audit.csv"), parse_dates=["date", "matures"])
        raw = backtest(past, original, months)
        reports[cohort] = summarize(raw, original, audit, months, calendar, cohort)
    adjusted_features, adjusted, adjusted_audit = annual_cases()
    raw = backtest(adjusted_features, adjusted, 12)
    reports["annual_split_adjusted"] = summarize(
        raw, adjusted, adjusted_audit, 12, calendar, "annual_split_adjusted",
    )
    (WORK / "coverage.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
