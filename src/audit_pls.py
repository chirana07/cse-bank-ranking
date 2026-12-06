"""Cross-check the packaged CSE study against its price and training records."""

import json

import joblib
import numpy as np
import pandas as pd

from src.data import HERE, HORIZONS, KEY, PRICE_PATH, features, inputs, trailing_expansion
from src.models import LAGGARD
from src.pls import ARTIFACTS, CANDIDATE, HORIZON, REPORTS, fit_pair, load_frames, training_window
from src.pls_backtest import FIRST, MIDDLE
from src.report import decision_schedules


def audit():
    raw = pd.read_csv(PRICE_PATH, parse_dates=["date"])
    assert raw.symbol.nunique() == 5
    assert not raw.duplicated(KEY).any() and raw.close.gt(0).all()
    prices, volume, _, _, flags, retrospective = inputs()
    past, outcomes = load_frames()
    records = pd.read_csv(REPORTS / "picks.csv",
                          parse_dates=["date", "target_end", "matures", "cutoff", "last_training_target"])
    assert not records.duplicated(["date", "model"]).any()
    assert records.groupby("date").model.nunique().eq(4).all()
    assert records.last_training_target.lt(records.cutoff).all()
    assert records.cutoff.le(records.date).all()

    # Rebuild outcomes directly from the two sets of raw closes.
    durations = records[["date", "target_end", "matures"]].drop_duplicates("date").sort_values("date")
    positions = prices.index.searchsorted(durations.matures, side="right") - 1
    np.testing.assert_array_equal(prices.index.take(positions), durations.target_end.to_numpy())
    assert durations.date.add(HORIZONS[HORIZON]).eq(durations.matures).all()
    start = prices.reindex(durations.date).to_numpy()
    end = prices.reindex(durations.target_end).to_numpy()
    returns = end / start - 1
    mean_other = (returns.sum(axis=1, keepdims=True) - returns) / (len(prices.columns) - 1)
    expected = pd.DataFrame(returns - mean_other, index=pd.DatetimeIndex(durations.date), columns=prices.columns)
    actual = expected.stack().rename("independent_excess").reset_index()
    cross = records.merge(actual, on=KEY, validate="many_to_one")
    assert len(cross) == len(records)
    np.testing.assert_allclose(cross.independent_excess, cross.peer_excess, atol=1e-11)
    assert cross.hit.eq(cross.independent_excess.gt(1e-10)).all()
    # Verify both dated exclusions for each retained target.
    starts = prices.index.get_indexer(durations.date)
    for left, right, mature in zip(starts, positions, durations.matures, strict=True):
        assert not flags.iloc[left:right + 1].any().any()
        assert not any(lo <= right and hi >= left and known <= mature for lo, hi, known in retrospective)

    # Truncate actual history near each market regime and replay one held-out pick.
    player = records.loc[records.model.eq(CANDIDATE)]
    examples = player.iloc[[0, len(player) // 2, -1]]
    for row in examples.itertuples(index=False):
        close, amount, flags_to_date = prices.loc[:row.date], volume.loc[:row.date], flags.loc[:row.date]
        prefix = features(close, amount, flags_to_date).merge(
            trailing_expansion(close, amount, flags_to_date), on=KEY, validate="one_to_one",
        )
        saved = past.loc[past.date.le(row.date)].reset_index(drop=True)
        pd.testing.assert_frame_equal(prefix, saved, atol=1e-11, rtol=1e-11)
        training = training_window(outcomes, row.cutoff)
        assert training.matures.max() == row.last_training_target
        _, reduced, _ = fit_pair(training)
        test = prefix.loc[prefix.date.eq(row.date)].sort_values("symbol")
        scored = reduced.predict(test).ravel()
        assert test.iloc[scored.argmax()].symbol == row.symbol
        np.testing.assert_allclose(scored.max(), row.score, atol=1e-10)

    monthly = pd.read_csv(REPORTS / "training_inputs.csv", parse_dates=["cutoff", "last_training_target"])
    assert monthly.cutoff.is_unique and monthly.last_training_target.lt(monthly.cutoff).all()
    assert monthly.features.map(lambda names: len(set(names.split("|"))) == 12).all()
    for row in monthly.itertuples(index=False):
        training = training_window(outcomes, row.cutoff)
        assert training.matures.max() == row.last_training_target
        assert training.date.nunique() == row.training_dates

    calendar = pd.DatetimeIndex(pd.read_csv(HERE / "calendar.csv", parse_dates=["date"]).date)
    origins = past.loc[past.date.ge(FIRST) & past.date.ge(monthly.cutoff.min()), "date"]
    schedule = decision_schedules(origins, HORIZONS[HORIZON], calendar)
    quarterly = schedule.loc[schedule.date.ge(MIDDLE)]
    for _, window in quarterly.groupby("phase"):
        assert np.all(window.date.iloc[1:].to_numpy() >=
                      (window.date.iloc[:-1] + HORIZONS[HORIZON]).to_numpy())
    rebuilt = records.merge(quarterly, on="date", validate="many_to_one") \
        .groupby(["phase", "model"], as_index=False).agg(dates=("date", "size"), hits=("hit", "sum"))
    pd.testing.assert_frame_equal(rebuilt, pd.read_csv(REPORTS / "quarterly.csv"))

    packaged = json.loads((ARTIFACTS / "dashboard.json").read_text())
    forecast = packaged["forecast"]
    origin = past.loc[past.date.eq(pd.Timestamp(forecast["origin"]))].sort_values("symbol")
    saved_model = joblib.load(ARTIFACTS / "model.joblib")["model"]
    banks = sorted(forecast["banks"], key=lambda entry: entry["symbol"])
    np.testing.assert_allclose(saved_model.predict(origin).ravel(), [entry["score"] for entry in banks])
    for bank in banks:
        np.testing.assert_allclose(bank["shap_reference"] + sum(part["value"] for part in bank["contributions"]),
                                   bank["score"], atol=1e-11)
        np.testing.assert_allclose(bank["lime"]["score"], bank["score"], atol=1e-4)

    recent = records.loc[records.period.eq("2023–2026")]
    paired = recent.pivot(index="date", columns="model", values="hit")
    model_hit, laggard_hit = paired[CANDIDATE], paired[LAGGARD]
    print(f"Raw rows {len(raw):,}; missing volume {raw.volume.isna().sum():,}; 5 bank symbols; 0 duplicate keys.")
    print(f"Rebuilt {len(records):,} scored picks across {len(durations):,} dates, checked "
          f"{len(monthly)} training cutoffs and replayed {len(examples)} from truncated histories.")
    print(f"Recent pairs: {model_hit.sum()}/{len(recent.date.unique())} model wins, {laggard_hit.sum()} laggard wins.")
    print(f"Model-only {int((model_hit & ~laggard_hit).sum())}; laggard-only {int((~model_hit & laggard_hit).sum())}.")
    print("Verified the quarterly windows, model file, and all five SHAP and LIME explanations.")


if __name__ == "__main__":
    audit()
