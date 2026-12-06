"""Recalculate long-horizon outcomes and verify point-in-time model scores."""

from io import StringIO

import numpy as np
import pandas as pd

from src.backtest import load_cases, selected_rows
from src.data import HERE, KEY, ROOT, features, inputs, outcomes

from .compare import LEGACY, WORK, model_scores
from .split_adjusted import adjusted_inputs


def recalculated_labels(prices, picks, period):
    dates = pd.DatetimeIndex(picks.date.unique()).sort_values()
    calendar_ends = dates + pd.DateOffset(months=period)
    closes = prices.index.take(prices.index.searchsorted(calendar_ends, side="right") - 1)
    endpoints = pd.DataFrame({"target_end": closes, "matures": calendar_ends}, index=dates)
    assert picks.target_end.eq(picks.date.map(endpoints.target_end)).all()
    assert picks.matures.eq(picks.date.map(endpoints.matures)).all()
    future = prices.loc[closes].to_numpy() / prices.loc[dates].to_numpy() - 1
    excess = (future * len(prices.columns) - future.sum(axis=1, keepdims=True)) / (len(prices.columns) - 1)
    row_index = dates.get_indexer(picks.date)
    bank_index = prices.columns.get_indexer(picks.symbol)
    np.testing.assert_allclose(excess[row_index, bank_index], picks.peer_excess, atol=1e-10)
    assert np.array_equal(excess[row_index, bank_index] > 1e-10, picks.hit.to_numpy())
    assert picks.latest_training_maturity.lt(picks.cutoff).all()
    assert picks.cutoff.le(picks.date).all()


def legacy_matches(picks, period):
    original = pd.read_csv(ROOT / f"data/backtest/{period}_months.csv", parse_dates=["date"])
    columns = KEY + ["hit"]
    previous = original.loc[
        original.model.eq("Ridge · bank one-hot") & original.date.dt.year.ge(2023) & original.hit.notna(), columns,
    ]
    result = picks.loc[picks.model.eq(LEGACY) & picks.date.dt.year.ge(2023), columns]
    for rows in (previous, result):
        rows["hit"] = rows.hit.astype(bool)
    pd.testing.assert_frame_equal(previous.sort_values(KEY).reset_index(drop=True),
                                  result.sort_values(KEY).reset_index(drop=True))


def partial_replay(past, labels, stored, prefix, period):
    cutoff = prefix.to_period("M").start_time
    at_origin = past.loc[past.date.between(cutoff, prefix)]
    raw_train = labels.loc[labels.matures.lt(cutoff)]
    scores = model_scores(raw_train.sort_values(KEY).reset_index(drop=True), at_origin, cutoff, period)
    recovered = pd.concat([selected_rows(at_origin, pred, name) for name, pred in scores.items()])
    check = recovered.merge(stored, on=["date", "model"], suffixes=("_rerun", "_stored"))
    assert len(check) > 0
    assert check.symbol_rerun.eq(check.symbol_stored).all()
    np.testing.assert_allclose(check.score_rerun, check.score_stored, atol=1e-10, rtol=1e-9)
    return len(check)


def verify():
    raw, volume, _, _, bad, delayed = inputs()
    adjusted, _, _, _, _ = adjusted_inputs()
    three = None
    for kind, months, prices in [("three_month", 3, raw), ("annual", 12, raw),
                                ("annual_split_adjusted", 12, adjusted)]:
        picks = pd.read_csv(WORK / f"{kind}_predictions.csv", parse_dates=[
            "date", "matures", "target_end", "latest_training_maturity", "cutoff",
        ])
        recalculated_labels(prices, picks, months)
        if kind != "annual_split_adjusted":
            legacy_matches(picks, months)
        if kind == "three_month":
            three = picks
        schedule = pd.read_csv(WORK / f"{kind}_scheduled_origins.csv", parse_dates=["date", "calendar_target"])
        for _, phase in schedule.groupby("phase"):
            assert (phase.date.to_numpy()[1:] >= phase.calendar_target.to_numpy()[:-1]).all()
        print(f"{kind}: independently verified {len(picks)} scored picks and all scheduled date intervals")

    archive_features = pd.read_csv(HERE / "engineered_features.csv", parse_dates=["date"])
    for prefix in pd.to_datetime(["2015-07-17", "2024-06-13"]):
        past = features(raw.loc[:prefix], volume.loc[:prefix], bad.loc[:prefix])
        model_features = archive_features.loc[archive_features.date.le(prefix)].reset_index(drop=True)
        pd.testing.assert_frame_equal(past, model_features, atol=1e-10, rtol=1e-10)
        label, _ = outcomes(raw.loc[:prefix], bad.loc[:prefix], delayed, pd.DateOffset(months=3))
        candidate_labels = past.merge(label, on=KEY, validate="one_to_one").sort_values(KEY)
        # The model uses the stored label CSV representation, which preserves
        # more precision for inputs than the forecast-only feature CSV.
        truncated_labels = pd.read_csv(
            StringIO(candidate_labels.to_csv(index=False, float_format="%.15g")),
            parse_dates=["date", "matures", "target_end"],
        )
        cutoff = prefix.to_period("M").start_time
        persisted_labels = load_cases("3 months").query("matures < @cutoff")
        prefix_labels = truncated_labels.query("matures < @cutoff")
        fields = KEY + ["target_end", "matures", "peer_excess", "hit"]
        pd.testing.assert_frame_equal(persisted_labels[fields].reset_index(drop=True),
                                      prefix_labels[fields].reset_index(drop=True), atol=1e-11, rtol=1e-10)
        rows = partial_replay(model_features, truncated_labels, three, prefix, 3)
        print(f"{prefix.date()}: truncated archive reproduced {rows} saved picks and scores")


if __name__ == "__main__":
    verify()
