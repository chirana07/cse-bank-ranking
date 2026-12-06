"""Test removing the two least influential feature bands from the selected ensemble."""

import pandas as pd
import numpy as np
from catboost import Pool

from src.dataset_release import BAND_SIZE, FEATURES, LABEL
from src.ensemble import (COLUMNS, HYBRID, RECENT, REPORTS, fit_catboost, fit_pls, inputs,
                          origins, pick_rows, read_training, windows)


def main():
    data = read_training()
    observed = origins(data)
    settings = pd.read_csv(REPORTS / "tuning.csv").iloc[0]
    config = {name: int(settings[name]) for name in ("depth", "iterations", "l2_leaf_reg")}
    config["learning_rate"] = float(settings.learning_rate)
    weight = float(settings.catboost_weight)
    development = observed.loc[observed.date.lt(RECENT)]
    sample = development.loc[development.date.isin(development.date.drop_duplicates().iloc[::9])]
    attributions = []
    for _, train, test in windows(data, sample):
        x, y, v = inputs(train), train.excess_band * BAND_SIZE, inputs(test)
        pls, model = fit_pls(x, y), fit_catboost(x, y, config)
        pls_shap = (v - x.mean()).to_numpy() * (pls[-1].coef_.ravel() / pls[0].scale_)
        cb_shap = model.get_feature_importance(Pool(v), type="ShapValues")[:, :-1]
        attributions.extend(np.abs((1 - weight) * pls_shap + weight * cb_shap))
    importance = pd.Series(np.mean(attributions, axis=0), COLUMNS).loc[FEATURES].sort_values()
    removed = importance.index[:2].tolist()
    retained = [field for field in COLUMNS if field not in removed]
    importance.rename("mean_absolute_shap").to_csv(REPORTS / "shap_importance.csv", index_label="field")
    estimates = []
    for _, train, test in windows(data, observed):
        x = inputs(train)[retained]
        y = train.excess_band * BAND_SIZE
        v = inputs(test)[retained]
        score = (1 - weight) * fit_pls(x, y).predict(v).ravel() + weight * fit_catboost(x, y, config).predict(v)
        estimates.append(test[["date", "period", "symbol", LABEL]].assign(score=score))
    selected = pick_rows(pd.concat(estimates))
    compare = selected.groupby("period")[LABEL].agg(["size", "sum"]).rename(columns={"size": "dates", "sum": "reduced_hits"})
    full = pd.read_csv(REPORTS / "periods.csv").query("model == @HYBRID").set_index("period")
    compare["full_hits"] = full.hits
    compare["removed"] = ", ".join(removed)
    compare.to_csv(REPORTS / "shap_ablation.csv")
    print(compare.to_string())


if __name__ == "__main__":
    main()
