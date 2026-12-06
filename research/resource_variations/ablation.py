"""Isolate the source of the joint ridge's historical gain."""

import numpy as np
import pandas as pd
import shap

from research.long_horizon_validation.compare import EARLY, MIDDLE, rolling_history
from research.long_horizon_validation.split_adjusted import WORK as CALENDARS
from research.three_month_improvement.run import trailing_expansion
from src.backtest import load_cases
from src.data import HERE, KEY, inputs
from src.models import BANK, LAGGARD, SHORT_LAGGARD, pipeline

from .compare import BASIC, PAIR_COLS, QUANT, RICH, WORK, predictions, ridge_score, scored_origins, summaries
from .confidence import LOOKBACKS, PERCENTILES, choice, quantile_decisions, summarize
from .features import FAMILIES, extra_features


def confidence_followup(forecasts, cases):
    names = ["Core ridge · penalty 10", "Core ridge · penalty 25",
             "Joint penalty 25 without Kalman", "Joint penalty 25 without OLS spreads"]
    rule = cases.loc[cases.model.eq(LAGGARD), ["date", "hit"]].rename(columns={"hit": "laggard_hit"})
    labels = cases.loc[cases.model.isin(names), ["date", "model", "hit", "year", "period"]].merge(
        rule, on="date", validate="many_to_one",
    )
    decisions = pd.concat([
        quantile_decisions(frame, n, q)
        for _, frame in forecasts.loc[forecasts.model.isin(names)].groupby("model")
        for n in LOOKBACKS for q in PERCENTILES
    ], ignore_index=True).merge(labels, on=["date", "model"], how="left", validate="many_to_one")
    paired = decisions.loc[decisions.hit.notna()]
    assert paired.groupby(["model", "policy"]).size().eq(2383).all()
    calendar = pd.read_csv(CALENDARS / "three_month_scheduled_origins.csv", parse_dates=["date"])
    scheduled = calendar.loc[calendar.date.ge(MIDDLE)].merge(decisions, on="date", validate="one_to_many")
    return {
        "ablation_filter_blocks": summarize(paired, ["model", "policy", "period"]),
        "ablation_filter_schedules": summarize(scheduled, ["model", "policy", "phase"]),
    }


def variants():
    joint = [*BASIC, *QUANT]
    cases = {f"Core ridge · penalty {a}": (BASIC, True, a) for a in (10, 25, 50, 100, 400)}
    cases.update({f"Joint ridge · penalty {a}": (joint, True, a) for a in (10, 25, 50, 100, 400)})
    for family, fields in {"OLS spreads": PAIR_COLS["hedge120"], **FAMILIES}.items():
        cases[f"Joint penalty 25 without {family}"] = ([x for x in joint if x not in fields], True, 25)
    cases["Joint penalty 25 without bank identity"] = (joint, False, 25)
    cases["Joint penalty 25 with log-price ratios instead of OLS"] = (
        [x for x in joint if x not in PAIR_COLS["hedge120"]] + PAIR_COLS["ratio120"], True, 25,
    )
    return cases


def shap_example(train, block):
    columns = [*BASIC, *QUANT]
    model = pipeline(BANK, columns).set_params(ridge__alpha=25)
    model.fit(train, train.peer_excess)
    processor, predictor = model.steps[0][1], model.steps[-1][1]
    background = processor.transform(train)
    x = processor.transform(block)
    explanation = shap.LinearExplainer(
        predictor, shap.maskers.Independent(background, max_samples=len(background)),
    )(x)
    np.testing.assert_allclose(explanation.base_values + explanation.values.sum(axis=1), model.predict(block),
                               rtol=1e-10, atol=1e-11)
    groups = np.array(["existing price and volume"] * len(BASIC) + ["OLS spreads"] * 2
                      + [k for k, v in FAMILIES.items() for _ in v]
                      + ["bank identity"] * (x.shape[1] - len(columns)))
    output = block[KEY].copy()
    output["score"] = model.predict(block)
    output["baseline"] = explanation.base_values
    for name in dict.fromkeys(groups):
        output[name] = explanation.values[:, groups == name].sum(axis=1)
    output["last_matured_training_target"] = train.matures.max()
    return output.sort_values("score", ascending=False)


def main():
    price, vol, _, _, bad, _ = inputs()
    extension = trailing_expansion(price, vol, bad).merge(extra_features(price, bad), on=KEY, validate="one_to_one")
    raw_labels = load_cases("3 months")
    labels = raw_labels.merge(extension, on=KEY, validate="one_to_one")
    past = pd.read_csv(HERE / "engineered_features.csv", parse_dates=["date"]).merge(extension, on=KEY,
                                                                                   validate="one_to_one")
    rows = past.loc[past.date.ge(EARLY)]
    table = []
    options = variants()
    latest = rows.date.max()
    for month, block in rows.groupby(rows.date.dt.to_period("M")):
        cutoff = month.start_time
        train = rolling_history(labels.loc[labels.matures.lt(cutoff)], cutoff)
        assert train.matures.max() < cutoff <= block.date.min()
        for name, (fields, bank, alpha) in options.items():
            estimate = ridge_score(train, block, fields, bank=bank, alpha=alpha)
            table.append(predictions(block, estimate, name, cutoff, train))
        if month == latest.to_period("M"):
            shap_example(train, block.loc[block.date.eq(latest)]).to_csv(WORK / "shap_example.csv", index=False,
                                                                         float_format="%.14g")
    frozen = pd.read_csv(WORK / "forecasts.csv", parse_dates=["date", "training_maturity", "cutoff"])
    for diagnostic, previous in [("Core ridge · penalty 100", RICH),
                                 ("Joint ridge · penalty 25", "Joint ridge with penalty 25")]:
        result = pd.concat([x for x in table if x.model.iloc[0] == diagnostic], ignore_index=True)
        reference = frozen.loc[frozen.model.eq(previous), KEY + ["score", "score_gap"]]
        joined = result.merge(reference, on=KEY, validate="one_to_one")
        assert len(joined) == len(result) == len(reference)
        for field in ("score", "score_gap"):
            np.testing.assert_allclose(joined[f"{field}_x"], joined[f"{field}_y"], rtol=1e-10, atol=1e-11)
    total = pd.concat([*table, frozen.loc[frozen.model.isin([RICH, LAGGARD, SHORT_LAGGARD])]], ignore_index=True)
    cases = scored_origins(total, raw_labels)
    years, blocks, phases = summaries(cases)
    selective = confidence_followup(total, cases)
    for name, output in {"ablation_blocks": blocks, "ablation_years": years, "ablation_schedules": phases,
                         **selective}.items():
        output.to_csv(WORK / f"{name}.csv", index=False, float_format="%.14g")
    print(blocks.pivot(index="model", columns="period", values="rate").round(4).to_string())
    print(phases.pivot(index="model", columns="phase", values="wins").to_string())
    daily = selective["ablation_filter_blocks"]
    chosen = daily.merge(choice(daily)[["model", "policy"]], on=["model", "policy"], validate="many_to_one")
    print(chosen[["model", "policy", "period", "retained", "wins", "laggard_wins", "win_rate", "laggard_rate"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
