"""Check maturity, coverage, and the information boundary of the extra features."""

import numpy as np
import pandas as pd

from src.backtest import load_cases
from src.data import KEY, inputs

from .run import LAGGARD, ROLLING_BANK, SHORT_LAGGARD, SWITCH, WORK, trailing_expansion


def verify():
    predictions = pd.read_csv(WORK / "predictions.csv", parse_dates=[
        "date", "matures", "cutoff", "latest_training_maturity", "gate_latest_maturity",
    ])
    board = pd.read_csv(WORK / "origin_decisions.csv", parse_dates=["date", "cutoff"])
    assert predictions.groupby("model").size().eq(2383).all()
    assert not predictions.duplicated(["date", "model"]).any()
    assert predictions.cutoff.le(predictions.date).all()
    assert predictions.latest_training_maturity.lt(predictions.cutoff).all()
    fit_gate = predictions.loc[predictions.gate_latest_maturity.notna()]
    assert fit_gate.gate_latest_maturity.lt(fit_gate.cutoff).all()
    decision = predictions.loc[predictions.model.eq(SWITCH)]
    decision = decision.merge(board[["date", "ridge_symbol", "laggard_symbol"]], on="date", validate="one_to_one")
    applied = decision.symbol.ne(decision.ridge_symbol)
    assert decision.loc[applied, "score"].ge(.65).all()
    assert decision.loc[applied, "symbol"].eq(decision.loc[applied, "laggard_symbol"]).all()

    label = load_cases("3 months")[KEY + ["hit", "peer_excess"]]
    checked = predictions.merge(label, on=KEY, suffixes=("", "_actual"), validate="many_to_one")
    assert checked.hit.eq(checked.hit_actual).all()
    np.testing.assert_allclose(checked.peer_excess, checked.peer_excess_actual, atol=1e-11)
    for cutoff, sample in board.groupby("cutoff"):
        earlier = board.loc[board.date.lt(cutoff) & board.date.ge(cutoff - pd.DateOffset(years=2))]
        if len(earlier) < 60:
            assert sample.gap_threshold.isna().all() and not sample.use.any()
        else:
            assert np.allclose(sample.gap_threshold, earlier.score_gap.median())
            assert sample.loc[sample.use, "score_gap"].ge(sample.loc[sample.use, "gap_threshold"] - 1e-12).all()

    price, volume, _, _, quality, _ = inputs()
    full = trailing_expansion(price, volume, quality)
    for date in ["2015-07-17", "2024-06-13"]:
        prefix = trailing_expansion(price.loc[:date], volume.loc[:date], quality.loc[:date])
        pd.testing.assert_frame_equal(prefix, full.loc[full.date.le(date)].reset_index(drop=True))
    subset = predictions.loc[predictions.model.isin([ROLLING_BANK, LAGGARD, SHORT_LAGGARD])]
    subset = subset.merge(board[["date", "use"]], on="date", validate="many_to_one")
    selected = subset.loc[subset.use].groupby(["period", "model"]).date.nunique().unstack()
    assert selected.nunique(axis=1).eq(1).all()
    print(f"Verified {len(predictions)} matched outcomes, chronological fits, selective cutoffs and truncated features.")


if __name__ == "__main__":
    verify()
