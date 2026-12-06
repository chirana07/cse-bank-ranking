"""Evaluate the numerical forecasts and the ranking on each market date."""

import numpy as np


def by_date(frame):
    score = frame.sort_values(["date", "score", "symbol"], ascending=[True, False, True]).copy()
    score["predicted_rank"] = score.groupby("date").cumcount() + 1
    score["best_excess"] = score.groupby("date").peer_excess.transform("max")
    score["gap_to_best"] = score.best_excess - score.peer_excess
    score["model_rank"] = score.groupby("date").score.rank()
    score["actual_rank"] = score.groupby("date").peer_excess.rank()
    correlations = score.pivot(index="date", columns="symbol", values="model_rank").corrwith(
        score.pivot(index="date", columns="symbol", values="actual_rank"), axis=1,
    )
    chosen = score.loc[score.predicted_rank.eq(1)].set_index("date").copy()
    chosen["rank_correlation"] = correlations
    chosen["top_two_has_winner"] = score.loc[score.predicted_rank.le(2)].groupby("date").leader.any()
    return chosen.reset_index()


def errors(frame):
    residual = frame.score - frame.peer_excess
    return {"mae_pp": 100 * residual.abs().mean(), "rmse_pp": 100 * np.sqrt(residual.pow(2).mean())}
