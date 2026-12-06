"""Check that the resource trials match the original dates and time boundaries."""

import numpy as np
import pandas as pd

from research.long_horizon_validation.split_adjusted import WORK as CALENDARS
from src.backtest import load_cases
from src.data import KEY, inputs

from .compare import WORK
from .features import extra_features


def verify():
    results = pd.read_csv(WORK / "matched_picks.csv",
                          parse_dates=["date", "matures", "cutoff", "training_maturity"])
    assert results.groupby("model").size().eq(2383).all()
    assert not results.duplicated(["date", "model"]).any()
    assert results.training_maturity.lt(results.cutoff).all()
    assert results.cutoff.le(results.date).all()
    close, _, _, _, flags, _ = inputs()
    label = load_cases("3 months")[KEY + ["hit", "peer_excess"]]
    audited = results.merge(label, on=KEY, suffixes=("", "_actual"), validate="many_to_one")
    assert len(audited) == len(results) and audited.hit.eq(audited.hit_actual).all()
    np.testing.assert_allclose(audited.peer_excess, audited.peer_excess_actual, rtol=1e-10, atol=1e-11)

    developed = extra_features(close, flags)
    for date in ["2015-07-17", "2024-06-13", "2026-06-12"]:
        early = extra_features(close.loc[:date], flags.loc[:date])
        pd.testing.assert_frame_equal(early, developed.loc[developed.date.le(date)].reset_index(drop=True),
                                      atol=1e-10, rtol=1e-10)
    forecasts = pd.read_csv(WORK / "forecasts.csv", parse_dates=["date", "cutoff"])
    decisions = pd.read_csv(WORK / "filter_predictions.csv", parse_dates=["date", "cutoff"])
    planned = decisions.loc[~decisions.policy.str.startswith("Calibration")]
    for model, block in planned.groupby("model"):
        orig = forecasts.loc[forecasts.model.eq(model)]
        for (cutoff, policy), rows in block.groupby(["cutoff", "policy"]):
            lookback, _, percentile = policy.split()
            past = orig.loc[orig.date.lt(cutoff) & orig.date.ge(cutoff - pd.DateOffset(years=int(lookback[:-1])))]
            if len(past) >= 60:
                expected = past.score_gap.quantile(int(percentile[1:]) / 100)
                np.testing.assert_allclose(rows.threshold, expected, atol=1e-12)
                assert rows.loc[rows.use].confidence.ge(expected - 1e-12).all()
            else:
                assert rows.threshold.isna().all() and not rows.use.any()

    schedule = pd.read_csv(CALENDARS / "three_month_scheduled_origins.csv", parse_dates=["date", "calendar_target"])
    for _, dates in schedule.groupby("phase"):
        assert (dates.date.to_numpy()[1:] >= dates.calendar_target.to_numpy()[:-1]).all()
    explanations = pd.read_csv(WORK / "shap_example.csv")
    parts = explanations.drop(columns=[*KEY, "score", "last_matured_training_target"]).sum(axis=1)
    np.testing.assert_allclose(parts, explanations.score, atol=1e-11)
    print(f"Verified {len(results):,} scored picks, past-only features and filter cutoffs, non-overlap, and SHAP.")


if __name__ == "__main__":
    verify()
