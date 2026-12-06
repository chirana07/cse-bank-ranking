"""Causal CSE features and screened outperformance labels."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "data/processed"
START = "2001-01-01"
PRICE_PATH = ROOT / "data/raw/prices.csv"
KEY = ["date", "symbol"]
HORIZONS = {
    **{f"{n} sessions": n for n in (5, 10, 15, 20, 30)},
    **{f"{n} months": pd.DateOffset(months=n) for n in (3, 6, 12)},
}
FEATURES = [
    "return_5", "return_20", "return_60", "return_120", "trend_change", "drawdown_60",
    "volatility_20", "volatility_60", "volume_ratio", "volume_trend", "relative_volume",
    "relative_20", "relative_60", "relative_120", "rank_60", "peer_return_60",
]

PLS_EXTRA_FEATURES = ["relative_30", "relative_90", "up_fraction_60", "traded_value_vs_median",
         "relative_traded_value", "volatility_ratio_20_to_60", "own_return_60_relative_to_history"]


def inputs():
    price_data = pd.read_csv(PRICE_PATH, parse_dates=["date"])
    raw = price_data.loc[price_data.date.ge(START) & price_data.volume.gt(0)].copy()
    assert not raw.duplicated(KEY).any() and raw.close.gt(0).all()
    prices = raw.pivot(index="date", columns="symbol", values="close").sort_index()
    volume = raw.pivot(index="date", columns="symbol", values="volume").reindex_like(prices)
    dates = prices.index
    actions = pd.read_csv(ROOT / "data/raw/corporate_actions.csv", parse_dates=["start_date", "end_date"])
    capital = actions.loc[actions.kind.isin(["split", "rights", "bonus"])]
    events = pd.DataFrame(False, index=dates, columns=prices.columns)
    known_events = events.copy()
    retrospective = []
    for event in capital.itertuples(index=False):
        left = dates.searchsorted(event.start_date, side="left")
        right = dates.searchsorted(event.end_date, side="right")
        if left < len(dates):
            # Map non-session effective dates to the next observed market session.
            col = events.columns.get_loc(event.symbol)
            events.iloc[left:max(left + 1, right), col] = True
            # Archive buffers around an allotment date screen realized labels.
            # For features, use them only from their last documented date.
            if event.date_basis.startswith(("Archive dates", "CSE table year")):
                first_known = dates.searchsorted(event.end_date, side="left")
                if first_known > left:
                    retrospective.append((left, first_known - 1, event.end_date))
                left = first_known
            if left < len(dates):
                known_events.iloc[left:max(left + 1, right), col] = True
    log_price = np.log(prices)
    # Compare each observed price with the last traded price. Long data gaps
    # are checked independently and no missing close is inserted in the price panel.
    suspicious = log_price.sub(log_price.ffill().shift()).abs().gt(np.log(1.25))
    return prices, volume, events, suspicious, known_events | suspicious, retrospective


def features(prices, volume, problems):
    known = prices.notna()
    prior_lookup = prices.ffill(limit=2)
    ret = np.log(prices).diff().mask(problems | problems.shift(1, fill_value=False))
    clean_prices = prices.mask(problems)
    summary = {}
    for window, fraction in [(5, .80), (20, .80), (60, .85), (120, .85)]:
        coverage = known.rolling(window + 1).mean().ge(fraction)
        # Cover the possible two-session age of the reference close as well.
        clear = problems.rolling(window + 3).sum().eq(0)
        summary[f"return_{window}"] = (prices / prior_lookup.shift(window) - 1).where(coverage & clear)
    summary["trend_change"] = summary["return_20"] - summary["return_60"] / 3
    summary["drawdown_60"] = clean_prices / clean_prices.rolling(60, min_periods=51).max() - 1
    summary["volatility_20"] = ret.rolling(20, min_periods=14).std()
    summary["volatility_60"] = ret.rolling(60, min_periods=45).std()
    usable_volume = volume.mask(problems)
    summary["volume_ratio"] = np.log(usable_volume / usable_volume.rolling(20, min_periods=16).median())
    summary["volume_trend"] = np.log(usable_volume.rolling(5, min_periods=4).mean() /
                                     usable_volume.rolling(60, min_periods=51).mean())
    relative = summary["volume_trend"]
    summary["relative_volume"] = relative.sub(relative.median(axis=1), axis=0)
    for window in (20, 60, 120):
        returns = summary[f"return_{window}"]
        summary[f"relative_{window}"] = returns.sub(returns.median(axis=1), axis=0)
    summary["rank_60"] = summary["return_60"].rank(axis=1, pct=True)
    median = summary["return_60"].median(axis=1)
    summary["peer_return_60"] = pd.DataFrame({symbol: median for symbol in prices.columns})
    summary["peer_return_60"].columns.name = "symbol"
    table = pd.concat({name: matrix.stack(dropna=False) for name, matrix in summary.items()}, axis=1)
    table = table.reset_index()
    eligible = summary["return_60"].notna().all(axis=1) & known.all(axis=1)
    eligible_dates = eligible.index[eligible]
    return table.loc[table.date.isin(eligible_dates), [*KEY, *FEATURES]].sort_values(KEY).reset_index(drop=True)


def trailing_expansion(prices, volume, problem):
    ret = np.log(prices).diff().mask(problem | problem.shift(1, fill_value=False))
    vol20 = ret.rolling(20, min_periods=14).std()
    vol60 = ret.rolling(60, min_periods=45).std()
    recent_value = np.log((prices * volume).mask(problem))
    log_value_trend = (recent_value.rolling(5, min_periods=4).median() -
                       recent_value.rolling(60, min_periods=45).median())
    values = {}
    available = prices.notna()
    for window in (30, 60, 90):
        eligible = available.rolling(window + 1).mean().ge(.85) & problem.rolling(window + 3).sum().eq(0)
        values[window] = (prices / prices.ffill(limit=2).shift(window) - 1).where(eligible)
    relative_60 = values[60].shift(1)
    level = relative_60.rolling(252, min_periods=170).median()
    variability = relative_60.rolling(252, min_periods=170).std()
    tables = {
        "relative_30": values[30].sub(values[30].median(axis=1), axis=0),
        "relative_90": values[90].sub(values[90].median(axis=1), axis=0),
        "up_fraction_60": ret.gt(0).where(ret.notna()).rolling(60, min_periods=45).mean(),
        "traded_value_vs_median": log_value_trend,
        "relative_traded_value": log_value_trend.sub(log_value_trend.median(axis=1), axis=0),
        "volatility_ratio_20_to_60": vol20 / vol60.replace(0, np.nan),
        "own_return_60_relative_to_history": ((values[60] - level) / variability.replace(0, np.nan)).clip(-5, 5),
    }
    return pd.concat({name: frame.stack(dropna=False) for name, frame in tables.items()}, axis=1).reset_index()


def endpoints(dates, horizon):
    start = np.arange(len(dates))
    if isinstance(horizon, int):
        keep = start + horizon < len(dates)
        start = start[keep]
        end = start + horizon
        return start, end, dates.take(end)
    target = dates + horizon
    end = dates.searchsorted(target, side="right") - 1
    valid = target <= dates[-1]
    return start[valid], end[valid], target[valid]


def max_missing_run(values):
    """Maximum consecutive missing sessions across the five share histories."""
    most = 0
    for bank in values.T:
        good_indices = np.flatnonzero(np.r_[True, bank, True])
        most = max(most, int(np.diff(good_indices).max() - 1))
    return most


def outcomes(prices, problems, retrospective, horizon):
    dates = prices.index
    start, end, maturity = endpoints(dates, horizon)
    values = prices.to_numpy()
    traded = np.isfinite(values)
    invalid = problems.to_numpy()
    selected, audit = [], []
    for origin, close, mature in zip(start, end, maturity):
        path = slice(origin, close + 1)
        if not (traded[origin].all() and traded[close].all()):
            status = "Missing origin or end price"
        elif invalid[path].any() or any(
            left <= close and right >= origin and known <= mature
            for left, right, known in retrospective
        ):
            status = "Corporate action or price discontinuity"
        else:
            coverage = traded[path].mean(axis=0).min()
            missing = max_missing_run(traded[path])
            if coverage < .85 or missing > 10:
                status = "Sparse price path"
            else:
                status = "Scorable"
                selected.append((origin, close, mature, coverage >= .95 and missing <= 5))
        audit.append((dates[origin], mature, status))
    origins, ends, matured, strict = zip(*selected)
    future = values[list(ends)] / values[list(origins)] - 1
    excess = (future * len(prices.columns) - future.sum(axis=1, keepdims=True)) / (len(prices.columns) - 1)
    return pd.DataFrame({
        "date": dates.take(origins).repeat(len(prices.columns)),
        "symbol": np.tile(prices.columns, len(origins)),
        "matures": pd.DatetimeIndex(matured).repeat(len(prices.columns)),
        "target_end": dates.take(ends).repeat(len(prices.columns)),
        "future_return": future.ravel(),
        "peer_excess": excess.ravel(),
        "leader": np.isclose(future, future.max(axis=1, keepdims=True), atol=1e-12, rtol=0).ravel(),
        "hit": (excess > 1e-10).ravel(),
        "strict": np.repeat(strict, len(prices.columns)),
    }), pd.DataFrame(audit, columns=["date", "matures", "status"])


def prepare():
    HERE.mkdir(parents=True, exist_ok=True)
    prices, volume, events, suspicious, concerns, retrospective = inputs()
    prices.index.to_series().to_csv(HERE / "calendar.csv", index=False)
    past = features(prices, volume, concerns)
    past.to_csv(HERE / "engineered_features.csv", index=False, float_format="%.12g")
    expanded = past.merge(trailing_expansion(prices, volume, concerns), on=KEY, validate="one_to_one")
    expanded.to_csv(HERE / "pls_features.csv", index=False, float_format="%.15g")
    audit_rows = prices.stack().rename("close").reset_index()
    lookup = suspicious.stack()
    audit_rows["flag"] = lookup.reindex(pd.MultiIndex.from_frame(audit_rows[KEY])).to_numpy()
    event_lookup = events.stack()
    audit_rows["covered_by_archive_action"] = event_lookup.reindex(pd.MultiIndex.from_frame(audit_rows[KEY])).to_numpy()
    audit_rows.loc[audit_rows.flag].to_csv(HERE / "price_discontinuities.csv", index=False)
    depths = pd.DataFrame({
        "year": prices.index.year, "origins_any_bank": 1,
        "origins_all_banks": prices.notna().all(axis=1).to_numpy(),
        "origins_with_complete_60_session_inputs": prices.index.isin(past.date),
    })
    depths.groupby("year").sum().to_csv(HERE / "preprocessing_coverage.csv")
    print("Market dates:", len(prices), "Price/volume pairs:", prices.count().sum(),
          "Feature dates:", past.date.nunique(), "Large price changes:", suspicious.sum().sum(), flush=True)
    results = {}
    for name, duration in HORIZONS.items():
        label, audit = outcomes(prices, concerns, retrospective, duration)
        labeled = past.merge(label, on=KEY, validate="one_to_one").sort_values(KEY).reset_index(drop=True)
        assert not labeled.empty and labeled.groupby("date").size().eq(5).all()
        print(name, labeled.groupby(labeled.date.dt.year).date.nunique().to_dict(), flush=True)
        labeled.to_csv(HERE / (name.replace(" ", "_") + "_labels.csv"), index=False, float_format="%.15g")
        audit.to_csv(HERE / (name.replace(" ", "_") + "_audit.csv"), index=False)
        results[name] = (labeled, audit)
    return past, results


if __name__ == "__main__":
    prepare()
