"""Test training-only LIME feature selection and PLS sensitivities."""

import numpy as np
import pandas as pd
from lime.lime_base import LimeBase
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

from research.long_horizon_validation.compare import rolling_history
from src.data import KEY
from src.lime_explanation import SEED, lime_explainer, local_explanation
from src.models import LAGGARD

from .compare import BASIC, RICH, WORK, history_window, predictions, ridge_score, scored_origins, summaries
from .evaluate_ridge import TUNED
from .pls_shap import PLS, checked_explanation, fitted_pls, shap_explainer
from .replacements import prepare, regression_and_ranking

SHAP12 = "PLS · SHAP top 12 numeric inputs"
MODES = ("continuous", "quartile")
BUDGETS = (8, 12, 16, 20)


def observed_explanation(row, transformed, predictor, width):
    same_bank = transformed[np.all(transformed[:, width:] == row[width:], axis=1)]
    distances = np.linalg.norm(same_bank[:, :width] - row[:width], axis=1)
    nearest = np.argsort(distances, kind="stable")[:120]
    local = np.vstack([row, same_bank[nearest]])
    distances = np.r_[0.0, distances[nearest]]
    bandwidth = max(float(np.median(distances[1:])), 1e-8)

    def kernel(values):
        return np.exp(-.5 * np.square(values / bandwidth))

    _, coefficients, fidelity, estimate = LimeBase(kernel, random_state=SEED).explain_instance_with_data(
        local[:, :width], predictor.predict(local).reshape(-1, 1), distances, 0, width,
        feature_selection="none", model_regressor=Ridge(alpha=.1),
    )
    return coefficients, fidelity, float(np.asarray(estimate).item())


def lime_importance(model, train, columns, modes=MODES, seed=SEED):
    processor, predictor = model.steps[0][1], model.steps[-1][1]
    transformed = processor.transform(train)
    width = len(columns)
    dates = train.date.drop_duplicates().sort_values()
    anchors = dates.iloc[np.linspace(0, len(dates) - 1, 3).astype(int)]
    examples = transformed[train.date.isin(anchors)]
    importance, fidelity = {}, {}
    for mode in modes:
        explainer = None if mode == "observed" else lime_explainer(transformed[:, :width], columns, mode, seed)
        local, local_r2 = [], []
        for row in examples:
            if mode == "observed":
                coefficients, score, _ = observed_explanation(row, transformed, predictor, width)
            else:
                explanation = local_explanation(explainer, row, predictor, width)
                coefficients, score = explanation.local_exp[1], explanation.score
            vector = np.zeros(width)
            for index, weight in coefficients:
                vector[index] = abs(weight)
            local.append(vector)
            local_r2.append(score)
        importance[mode] = np.mean(local, axis=0)
        fidelity[mode] = np.mean(local_r2)
    return importance, fidelity


def sorted_fields(values, count):
    index = np.argsort(-np.asarray(values), kind="stable")[:count]
    return [BASIC[i] for i in index]


def explain_example(model, train, frame, columns, mode, name):
    processor, model_core = model.steps[0][1], model.steps[-1][1]
    n = len(columns)
    background = processor.transform(train)
    explainer = None if mode == "observed" else lime_explainer(background[:, :n], columns, mode, SEED)
    rows = []
    values = processor.transform(frame)
    for (date, symbol), row in zip(frame[KEY].itertuples(index=False, name=None), values, strict=True):
        if mode == "observed":
            coefficients, fidelity, estimate = observed_explanation(row, background, model_core, n)
            details = [((columns[index], weight), (index, weight)) for index, weight in coefficients]
        else:
            explanation = local_explanation(explainer, row, model_core, n, samples=1536)
            details = zip(explanation.as_list(), explanation.local_exp[1], strict=True)
            fidelity, estimate = explanation.score, float(np.asarray(explanation.local_pred).item())
        for (description, _), (index, weight) in details:
            rows.append({"date": date, "symbol": symbol, "model": name, "lime_mode": mode,
                         "field": columns[index], "condition": description, "weight": weight,
                         "model_score": model_core.predict(row.reshape(1, -1)).item(),
                         "lime_score": estimate, "local_r2": fidelity})
    return rows


def backtest(labels, rows):
    picked, bank_scores, audit, examples = [], [], [], []
    last = rows.date.max()
    for month, block in rows.groupby(rows.date.dt.to_period("M")):
        cutoff = month.start_time
        eligible = labels.loc[labels.matures.lt(cutoff)]
        train = rolling_history(eligible, cutoff)
        assert train.matures.max() < cutoff <= block.date.min()
        full = fitted_pls(train, BASIC)
        processor, explainer = shap_explainer(full, train)
        attribution = checked_explanation(full, processor, explainer, train)
        shap_rank = np.abs(attribution.values[:, :len(BASIC)]).mean(axis=0)
        lime_rank, fidelity = lime_importance(full, train, BASIC, modes=(*MODES, "observed"))
        rank_mix = np.mean([rankdata(lime_rank[mode]) for mode in MODES], axis=0)
        consensus = np.mean([rankdata(shap_rank), rankdata(lime_rank["continuous"])], axis=0)
        second, _ = lime_importance(full, train, BASIC, modes=("continuous",), seed=SEED + 29)
        stable_rank = np.mean([rankdata(lime_rank["continuous"]), rankdata(second["continuous"])], axis=0)

        options = {SHAP12: (train, sorted_fields(shap_rank, 12), 8, None)}
        for method, rank in {**lime_rank, "mixed ranks": rank_mix}.items():
            for count in BUDGETS:
                options[f"PLS · LIME {method} · {count} inputs"] = (train, sorted_fields(rank, count), 8, None)
        for count in BUDGETS:
            options[f"PLS · LIME and SHAP consensus · {count} inputs"] = (train, sorted_fields(consensus, count), 8, None)
        options["PLS · LIME stable continuous · 12 inputs"] = (train, sorted_fields(stable_rank, 12), 8, None)
        for n in (6, 10):
            options[f"PLS · LIME continuous · 12 inputs · {n} components"] = (
                train, sorted_fields(lime_rank["continuous"], 12), n, None,
            )
            options[f"PLS · SHAP · 12 inputs · {n} components"] = (train, sorted_fields(shap_rank, 12), n, None)
        for mode, rank in (("LIME continuous", lime_rank["continuous"]), ("SHAP", shap_rank)):
            fields = sorted_fields(rank, 12)
            options[f"PLS · {mode} · 12 inputs · clipped target"] = (train, fields, 8, .02)
            for years in (3, 8):
                window = history_window(eligible, cutoff, years)
                options[f"PLS · {mode} · 12 inputs · {years}-year fit"] = (window, fields, 8, None)

        estimates = {PLS: (full.predict(block).ravel(), train),
                     TUNED: (ridge_score(train, block, BASIC, alpha=10), train)}
        for name, (history, fields, n, clip_quantile) in options.items():
            assert history.matures.max() < cutoff
            model = fitted_pls(history, fields, n, clip_quantile)
            estimates[name] = (model.predict(block).ravel(), history)
            audit.append({"cutoff": cutoff, "model": name, "fields": "|".join(fields),
                          "last_training_target": history.matures.max(), "training_dates": history.date.nunique(),
                          "full_lime_continuous_r2": fidelity["continuous"],
                          "full_lime_quartile_r2": fidelity["quartile"],
                          "full_lime_observed_r2": fidelity["observed"]})
            if block.date.eq(last).any():
                mode = next((variant for variant in ("quartile", "observed") if f"LIME {variant}" in name),
                            "continuous")
                examples.extend(explain_example(model, history, block.loc[block.date.eq(last)], fields, mode, name))

        for name, (values, history) in estimates.items():
            assert np.isfinite(values).all()
            picked.append(predictions(block, values, name, cutoff, history))
            bank_scores.append(block[KEY].assign(model=name, score=values))
    return (pd.concat(picked, ignore_index=True), pd.concat(bank_scores, ignore_index=True),
            pd.DataFrame(audit), pd.DataFrame(examples))


def promotion_table(blocks, quarterly):
    daily = blocks.pivot(index="model", columns="period", values="rate")
    quarter = quarterly.pivot(index="model", columns="phase", values="wins")
    candidates = daily.drop(index=[RICH, LAGGARD, TUNED, PLS, SHAP12])
    daily_diff = candidates.sub(daily.loc[SHAP12], axis=1)
    quarter_diff = quarter.loc[candidates.index].sub(quarter.loc[SHAP12], axis=1)
    selection = pd.DataFrame({
        "improved_blocks": daily_diff.gt(0).sum(axis=1),
        "worst_block_difference": daily_diff.min(axis=1),
        "recent_difference": daily_diff["2023–2026"],
        "net_quarterly_wins": quarter_diff.sum(axis=1),
        "improved_schedules": quarter_diff.gt(0).sum(axis=1),
        "matched_or_improved_schedules": quarter_diff.ge(0).sum(axis=1),
        "worst_schedule_difference": quarter_diff.min(axis=1),
    })
    selection["promote"] = (
        selection.improved_blocks.ge(2) & selection.recent_difference.ge(0)
        & selection.improved_schedules.ge(1) & selection.matched_or_improved_schedules.ge(2)
        & selection.worst_schedule_difference.ge(-1)
    )
    return selection.sort_values(
        ["promote", "net_quarterly_wins", "worst_block_difference", "recent_difference"], ascending=False,
    )


def main():
    raw, labels, rows, dates = prepare()
    candidate, banks, audit, examples = backtest(labels, rows)
    original = pd.read_csv(WORK / "matched_picks.csv", parse_dates=["date", "cutoff", "training_maturity"])
    baseline = original.loc[original.model.isin([RICH, LAGGARD]), candidate.columns]
    cases = scored_origins(pd.concat([candidate, baseline], ignore_index=True), raw)
    years, blocks, quarterly = summaries(cases)
    before = pd.read_csv(WORK / "pls_shap_blocks.csv").query("model in [@PLS, @SHAP12]")
    after = blocks.query("model in [@PLS, @SHAP12]")
    fields = ["dates", "wins", "rate"]
    keys = ["period", "model"]
    np.testing.assert_allclose(before.set_index(keys)[fields].sort_index(), after.set_index(keys)[fields].sort_index(),
                               atol=1e-11, rtol=1e-11)
    metrics = regression_and_ranking(banks, raw, dates)
    selection = promotion_table(blocks, quarterly)
    output = {"pls_lime_blocks": blocks, "pls_lime_schedules": quarterly, "pls_lime_years": years,
              "pls_lime_metrics": metrics, "pls_lime_inputs": audit, "pls_lime_example": examples,
              "pls_lime_selection": selection.reset_index()}
    for name, frame in output.items():
        frame.to_csv(WORK / f"{name}.csv", index=False, float_format="%.12g")
    print(blocks.pivot(index="model", columns="period", values="rate").round(4).to_string())
    print(quarterly.pivot(index="model", columns="phase", values="wins").to_string())
    print(selection.round(4).to_string())


if __name__ == "__main__":
    main()
