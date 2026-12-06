"""Test whether training-only SHAP feature selection improves the eight-component PLS."""

import numpy as np
import pandas as pd

from research.long_horizon_validation.compare import rolling_history
from src.data import KEY
from src.models import LAGGARD
from src.pls import PLS, checked_explanation, fitted_pls, shap_explainer

from .compare import BASIC, RICH, WORK, predictions, scored_origins, summaries
from .replacements import prepare, regression_and_ranking

BUDGETS = (12, 16, 20)


def backtest(labels, rows):
    scores = []
    all_banks = []
    chosen_fields = []
    example_date = rows.date.max()
    for month, block in rows.groupby(rows.date.dt.to_period("M")):
        cutoff = month.start_time
        train = rolling_history(labels.loc[labels.matures.lt(cutoff)], cutoff)
        assert train.matures.max() < cutoff <= block.date.min()
        full = fitted_pls(train, BASIC)
        processor, explainer = shap_explainer(full, train)
        attribution = checked_explanation(full, processor, explainer, train).values
        impact = np.abs(attribution[:, :len(BASIC)]).mean(axis=0)
        ranking = np.argsort(-impact, kind="stable")
        for count in BUDGETS:
            names = [BASIC[i] for i in ranking[:count]]
            reduced = fitted_pls(train, names)
            values = reduced.predict(block).ravel()
            name = f"PLS · SHAP top {count} numeric inputs"
            scores.append(predictions(block, values, name, cutoff, train))
            all_banks.append(block[KEY].assign(score=values, model=name))
            chosen_fields.append({"cutoff": cutoff, "model": name, "fields": "|".join(names)})
            if count == 12 and block.date.eq(example_date).any():
                recent = block.loc[block.date.eq(example_date)]
                reduced_processor, reduced_explainer = shap_explainer(reduced, train)
                report = checked_explanation(reduced, reduced_processor, reduced_explainer, recent)
                example = recent[KEY].assign(score=reduced.predict(recent).ravel(), baseline=report.base_values,
                                             bank_identity=report.values[:, count:].sum(axis=1))
                example[names] = report.values[:, :count]
                example.sort_values("score", ascending=False).to_csv(WORK / "pls_shap_example.csv", index=False,
                                                                       float_format="%.12g")
        values = full.predict(block).ravel()
        scores.append(predictions(block, values, PLS, cutoff, train))
        all_banks.append(block[KEY].assign(score=values, model=PLS))
    return pd.concat(scores, ignore_index=True), pd.concat(all_banks, ignore_index=True), pd.DataFrame(chosen_fields)


def main():
    raw, labels, rows, dates = prepare()
    scores, bank_scores, fields = backtest(labels, rows)
    previous = pd.read_csv(WORK / "matched_picks.csv", parse_dates=["date", "cutoff", "training_maturity"])
    forecasts = pd.concat([scores, previous.loc[previous.model.isin([RICH, LAGGARD]), scores.columns]],
                          ignore_index=True)
    cases = scored_origins(forecasts, raw)
    years, blocks, quarterly = summaries(cases)
    reference = pd.read_csv(WORK / "replacement_blocks.csv").query("model == @PLS").sort_values("period")
    reproduced = blocks.query("model == @PLS").sort_values("period")
    np.testing.assert_allclose(reference[["dates", "wins", "rate"]], reproduced[["dates", "wins", "rate"]],
                               atol=1e-11, rtol=1e-11)
    metrics = regression_and_ranking(bank_scores, raw, dates)
    for name, data in {"pls_shap_blocks": blocks, "pls_shap_years": years, "pls_shap_schedules": quarterly,
                       "pls_shap_metrics": metrics, "pls_shap_inputs": fields}.items():
        data.to_csv(WORK / f"{name}.csv", index=False, float_format="%.12g")
    print(blocks.pivot(index="model", columns="period", values="rate").round(4).to_string())
    print(quarterly.pivot(index="model", columns="phase", values="wins").to_string())


if __name__ == "__main__":
    main()
