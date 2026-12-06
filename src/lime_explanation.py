"""Compute reproducible local LIME explanations for numeric inputs by bank."""

from functools import partial

import numpy as np
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import Ridge


SEED = 41
SAMPLES = 384


def conditioned_prediction(numeric, predictor, identity):
    one_hot = np.broadcast_to(identity, (len(numeric), len(identity)))
    return predictor.predict(np.column_stack([numeric, one_hot])).ravel()


def lime_explainer(numeric, columns, mode="continuous", seed=SEED):
    return LimeTabularExplainer(
        numeric, mode="regression", feature_names=list(columns), feature_selection="none",
        discretize_continuous=mode == "quartile", discretizer="quartile",
        sample_around_instance=True, random_state=seed,
    )


def local_explanation(explainer, row, predictor, width, samples=SAMPLES):
    predict = partial(conditioned_prediction, predictor=predictor, identity=row[width:])
    return explainer.explain_instance(
        row[:width], predict, num_features=width, num_samples=samples, model_regressor=Ridge(alpha=.1),
    )


def explain_forecast(model, train, origin, columns):
    transformer, predictor = model.steps[0][1], model.steps[-1][1]
    width = len(columns)
    explainer = lime_explainer(transformer.transform(train)[:, :width], columns)
    results = []
    for row in transformer.transform(origin):
        explanation = local_explanation(explainer, row, predictor, width, samples=1536)
        results.append({
            "local_score": float(np.asarray(explanation.local_pred).item()),
            "local_r2": float(explanation.score),
            "weights": [(columns[index], float(value)) for index, value in explanation.local_exp[1]],
        })
    return results
