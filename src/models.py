"""Fit compact tabular models and point-in-time benchmark rules."""

import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data import FEATURES

LAGGARD = "60-session laggard"
SHORT_LAGGARD = "5-session laggard"
QUARTILE = "Historical relative-strength rule"
RULES = (LAGGARD, SHORT_LAGGARD, QUARTILE)
RIDGE = "Ridge · recent history"
FULL = "Ridge · full history"
RECENCY = "Ridge · weighted recent data"
XAI = "Ridge · SHAP-selected inputs"
BANK = "Ridge · bank one-hot"
LOGIT = "Logistic regression"
TREE = "Shallow tree"
MODELS = (RIDGE, FULL, RECENCY, XAI, BANK, LOGIT, TREE)
CLASSIFIERS = {LOGIT, TREE}
EVALUATION = pd.Timestamp("2020-01-01")
CHECK = pd.Timestamp("2023-01-01")
SHORT_HISTORY = pd.Timestamp("2017-01-01")
MIN_SHORT_DATES = 60


def training_for(rows, name):
    if name in {RIDGE, XAI, LOGIT, TREE, BANK}:
        return rows.loc[rows.date.ge(SHORT_HISTORY)]
    return rows


def pipeline(name, columns):
    if name == TREE:
        estimator = DecisionTreeClassifier(max_depth=2, min_samples_leaf=60, random_state=19)
    elif name == LOGIT:
        estimator = LogisticRegression(C=.1, max_iter=500)
    else:
        estimator = Ridge(alpha=100)
    numeric = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if name != TREE:
        numeric.append(("scale", StandardScaler()))
    sources = [("numeric", Pipeline(numeric), columns)]
    if name == BANK:
        sources.append(("bank", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["symbol"]))
    return make_pipeline(ColumnTransformer(sources), estimator)


def explainer(model, train):
    preprocess, predictor = model.steps[0][1], model.steps[-1][1]
    values = preprocess.transform(train)
    if isinstance(predictor, DecisionTreeClassifier):
        return shap.TreeExplainer(predictor)
    return shap.LinearExplainer(predictor, shap.maskers.Independent(values, max_samples=len(values)))


def fit(name, history, cutoff, full_ridge=None):
    train = training_for(history, name)
    columns = FEATURES.copy()
    if name == XAI:
        if full_ridge is None:
            full_ridge = fit(RIDGE, history, cutoff)
        importance = explain(full_ridge, train, train)["values"]
        ranking = np.argsort(-np.abs(importance).mean(axis=0), kind="stable")
        columns = [FEATURES[i] for i in ranking[:8]]
    model = pipeline(name, columns)
    target = train.hit if name in CLASSIFIERS else train.peer_excess
    if name == RECENCY:
        age = (cutoff - train.matures).dt.days.to_numpy()
        weight = np.exp2(-age / (365.25 * 3))
        model.fit(train, target, ridge__sample_weight=weight / weight.mean())
    else:
        model.fit(train, target)
    return model


def score(model, name, frame):
    if name in CLASSIFIERS:
        return model.predict_proba(frame)[:, 1]
    return model.predict(frame)


def explain(model, train, rows):
    preprocess, predict = model.steps[0][1], model.steps[-1][1]
    values = preprocess.transform(rows)
    answer = explainer(model, train)(values)
    phi, offset = np.asarray(answer.values), np.asarray(answer.base_values)
    names = [name.split("__", 1)[-1] for name in preprocess.get_feature_names_out()]
    if isinstance(predict, DecisionTreeClassifier):
        phi, offset = phi[:, :, 1], offset[:, 1]
        target = predict.predict_proba(values)[:, 1]
        output = "probability"
    elif isinstance(predict, LogisticRegression):
        target = predict.decision_function(values)
        output = "log odds"
    else:
        target = predict.predict(values)
        output = "relative return"
    np.testing.assert_allclose(offset.reshape(-1) + phi.sum(axis=1), target, atol=1e-7)
    return {"baseline": offset.reshape(-1), "values": phi, "names": names, "output": output}


def rules(history, frame):
    earlier = history.return_5 - history.groupby("date").return_5.transform("median")
    current = frame.return_5 - frame.groupby("date").return_5.transform("median")
    edges = earlier.dropna().quantile([.25, .5, .75]).to_numpy()
    groups = np.searchsorted(edges, earlier, side="right")
    rates = history.hit.groupby(groups).mean()
    recent = np.searchsorted(edges, current, side="right")
    return {
        LAGGARD: -frame.return_60.to_numpy(),
        SHORT_LAGGARD: -frame.return_5.fillna(np.inf).to_numpy(),
        QUARTILE: pd.Series(recent).map(rates).fillna(history.hit.mean()).to_numpy(),
    }
