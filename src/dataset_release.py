"""Derive the released Sri Lankan classification dataset from the saved CSE research snapshot."""

import numpy as np
import pandas as pd

from src.data import KEY, ROOT
from src.pls import load_frames

PUBLIC_DATA = ROOT / "data/published"
TRAINING_CSV = PUBLIC_DATA / "bank_outperformance.csv"
SCENARIOS_CSV = PUBLIC_DATA / "forecast_inputs.csv"
CALENDAR_CSV = PUBLIC_DATA / "forecast_calendar.csv"
BANKS = {
    "COMB": "Commercial Bank", "HNB": "Hatton National Bank", "NTB": "Nations Trust Bank",
    "SAMP": "Sampath Bank", "SEYB": "Seylan Bank",
}
RANK = "trailing_rank_60"
COLUMNS = {
    "relative_20_band": ("relative_20", (-.08, -.025, .025, .08), "20-session return versus sector median"),
    "relative_60_band": ("relative_60", (-.12, -.035, .035, .12), "60-session return versus sector median"),
    "relative_120_band": ("relative_120", (-.20, -.06, .06, .20), "120-session return versus sector median"),
    "drawdown_band": ("drawdown_60", (-.25, -.12, -.06, -.02), "Drawdown from the 60-session high"),
    "volatility_band": ("volatility_60", (.008, .014, .022, .035), "60-session daily return volatility"),
    "volume_band": ("relative_volume", (-.7, -.25, .25, .7), "Volume trend versus the other banks"),
    "value_band": ("relative_traded_value", (-.7, -.25, .25, .7), "Traded value trend versus the other banks"),
    "sector_band": ("peer_return_60", (-.12, -.04, .04, .12), "Median bank return over 60 sessions"),
    "up_fraction_band": ("up_fraction_60", (.34, .45, .55, .66), "Share of up sessions over 60 sessions"),
    "trend_change_band": ("trend_change", (-.09, -.025, .025, .09), "20-session return minus one-third of 60-session return"),
}
FEATURES = [RANK, *COLUMNS]
LABEL = "beat_peers"
TARGET = "excess_band"
BAND_SIZE = .025


def derive(frame):
    ordered = frame.sort_values(KEY)
    derived = ordered[KEY].copy()
    derived[RANK] = ordered.groupby("date").return_60.rank(method="first").astype(int)
    for key, (source, cuts, _) in COLUMNS.items():
        values = ordered[source]
        derived[key] = np.where(values.notna(), 1 + np.searchsorted(cuts, values, side="right"), 0).astype(int)
    derived["symbol"] = derived.symbol.str.split(".").str[0]
    assert set(derived.symbol) == set(BANKS)
    assert derived.groupby("date").size().eq(len(BANKS)).all()
    return derived


def build():
    past, labels = load_frames()
    published = derive(past)
    labels = labels[KEY + ["target_end", "matures", "hit", "leader", "peer_excess"]].copy()
    labels["symbol"] = labels.symbol.str.split(".").str[0]
    training = published.merge(labels, on=KEY, validate="one_to_one").rename(columns={"hit": LABEL})
    training[[LABEL, "leader"]] = training[[LABEL, "leader"]].astype(int)
    training[TARGET] = (training.pop("peer_excess").clip(-.4, .4) / BAND_SIZE).round().astype(int)
    assert len(training) == len(labels)
    PUBLIC_DATA.mkdir(parents=True, exist_ok=True)
    training.to_csv(TRAINING_CSV, index=False)
    latest = published.date.max()
    published.loc[published.date.eq(latest)].to_csv(SCENARIOS_CSV, index=False)
    published[["date"]].drop_duplicates().to_csv(CALENDAR_CSV, index=False)
    print(f"Released {len(training):,} labeled bank-date rows and {len(BANKS)} sample inputs for {latest.date()}.")


if __name__ == "__main__":
    build()
