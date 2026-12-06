"""Apply the archived effective-date share ratios to the annual sensitivity."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ROOT, KEY, features, inputs, outcomes

WORK = Path(__file__).resolve().parent
PIN = "7903c390c1b94e050e62440e32b6a5b2d0c399e7"


def adjusted_inputs():
    close, volume, _, _, _, _ = inputs()
    dates = close.index
    actions = pd.read_csv(ROOT / "data/raw/corporate_actions.csv", parse_dates=["start_date", "end_date"])
    splits = pd.read_csv(WORK / "split_ratios.csv", parse_dates=["date"])
    reference = actions.loc[actions.kind.eq("split"), ["symbol", "start_date", "source"]].rename(
        columns={"start_date": "date"},
    )
    keys = ["date", "symbol", "source"]
    pd.testing.assert_frame_equal(splits[keys].sort_values(keys).reset_index(drop=True),
                                  reference[keys].sort_values(keys).reset_index(drop=True))
    multipliers = pd.DataFrame(1.0, index=dates, columns=close.columns)
    audit = []
    for row in splits.itertuples(index=False):
        slot = dates.searchsorted(row.date)
        age = close[row.symbol].dropna()
        before = age.loc[age.index < row.date]
        after = age.loc[age.index >= row.date]
        ratio = row.new_shares / row.old_shares
        raw_return = after.iloc[0] / before.iloc[-1] - 1
        adjusted_return = (1 + raw_return) * ratio - 1
        if not abs(np.log1p(adjusted_return)) < np.log(1.25):
            raise ValueError(f"Unresolved price discontinuity at {row.symbol} {row.date.date()}")
        multipliers.iloc[slot, multipliers.columns.get_loc(row.symbol)] *= ratio
        source_url = (f"https://raw.githubusercontent.com/TradeIQ-CSE/cse-dataset/{PIN}"
                      f"/historical_data/csv/stock_data/{row.source}")
        audit.append((row.symbol, row.date, before.index[-1], after.index[0], ratio,
                      raw_return, adjusted_return, source_url))
    audit_fields = ["symbol", "effective_date", "last_price_before", "first_price_after",
                    "share_multiplier", "raw_return", "split_comparable_return", "source_url"]
    adjustment_audit = pd.DataFrame(audit, columns=audit_fields)
    cumulative = multipliers.cumprod()
    adjusted = close * cumulative
    adjusted_volume = volume / cumulative

    known = pd.DataFrame(False, index=dates, columns=close.columns)
    retrospective = []
    for event in actions.loc[actions.kind.isin(["rights", "bonus"])].itertuples(index=False):
        left = dates.searchsorted(event.start_date)
        right = dates.searchsorted(event.end_date, side="right")
        if event.date_basis.startswith(("Archive dates", "CSE table year")):
            known_from = dates.searchsorted(event.end_date)
            if known_from > left:
                retrospective.append((left, known_from - 1, event.end_date))
            left = known_from
        if left < len(dates):
            known.iloc[left:max(left + 1, right), known.columns.get_loc(event.symbol)] = True
    log_price = np.log(adjusted)
    suspicious = log_price.sub(log_price.ffill().shift()).abs().gt(np.log(1.25))
    return adjusted, adjusted_volume, known | suspicious, retrospective, adjustment_audit


def annual_cases():
    close, volume, concerns, retrospective, evidence = adjusted_inputs()
    past = features(close, volume, concerns)
    label, audit = outcomes(close, concerns, retrospective, pd.DateOffset(months=12))
    evidence.to_csv(WORK / "split_adjustment_audit.csv", index=False, float_format="%.12g")
    return past, past.merge(label, on=KEY, validate="one_to_one"), audit
