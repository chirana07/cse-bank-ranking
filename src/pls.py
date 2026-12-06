"""Train and explain the selected three-month PLS specification."""

import numpy as np
import pandas as pd
import shap
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline

from src.backtest import load_cases
from src.data import FEATURES, HERE, KEY, PLS_EXTRA_FEATURES, ROOT
from src.models import BANK, pipeline

HORIZON = "3 months"
PLS = "PLS · 8 components"
CANDIDATE = "PLS · SHAP top 12 numeric inputs"
COMPONENTS = 8
FEATURE_BUDGET = 12
COLUMNS = [*FEATURES, *PLS_EXTRA_FEATURES]
REPORTS = ROOT / "reports/pls"
ARTIFACTS = ROOT / "artifacts_pls"


def load_frames():
    past = pd.read_csv(HERE / "pls_features.csv", parse_dates=["date"])
    outcomes = load_cases(HORIZON)
    labels = outcomes.merge(past[KEY + PLS_EXTRA_FEATURES], on=KEY, validate="one_to_one")
    return past, labels


def training_window(labels, cutoff):
    eligible = labels.loc[labels.matures.lt(cutoff)]
    trailing = eligible.loc[eligible.date.ge(cutoff - pd.DateOffset(years=5))]
    return trailing if trailing.date.nunique() >= 60 else eligible


def fitted_pls(train, columns, components=COMPONENTS, clip_quantile=None):
    preprocessor = pipeline(BANK, columns).steps[0][1]
    result = make_pipeline(preprocessor, PLSRegression(n_components=components, scale=False))
    target = train.peer_excess
    if clip_quantile is not None:
        target = target.clip(target.quantile(clip_quantile), target.quantile(1 - clip_quantile))
    result.fit(train, target)
    return result


def shap_explainer(model, train):
    processor, regressor = model.steps[0][1], model.steps[-1][1]
    background = processor.transform(train)
    origin = regressor.predict(np.zeros((1, background.shape[1]))).item()
    explanation = shap.LinearExplainer(
        (regressor.coef_.ravel(), origin),
        shap.maskers.Independent(background, max_samples=len(background)),
    )
    return processor, explanation


def checked_explanation(model, processor, explainer, data):
    output = explainer(processor.transform(data))
    np.testing.assert_allclose(output.base_values + output.values.sum(axis=1), model.predict(data).ravel(),
                               atol=1e-10, rtol=1e-10)
    return output


def fit_pair(train):
    full = fitted_pls(train, COLUMNS)
    processor, explainer = shap_explainer(full, train)
    attribution = checked_explanation(full, processor, explainer, train)
    weight = np.abs(attribution.values[:, :len(COLUMNS)]).mean(axis=0)
    ordered = np.argsort(-weight, kind="stable")
    fields = [COLUMNS[i] for i in ordered[:FEATURE_BUDGET]]
    return full, fitted_pls(train, fields), fields
