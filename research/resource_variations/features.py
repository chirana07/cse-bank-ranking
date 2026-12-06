"""Point-in-time adaptations of the resources to the daily CSE price panel."""

from itertools import permutations

import numpy as np
import pandas as pd


WINDOWS = (60, 120, 240)
FAMILIES = {
    "AR": ["ar_forecast", "ar_speed"],
    "PCA": ["pca_residual20", "pca_residual60", "pca_residual_risk"],
    "Kalman": ["kalman_z_slow", "kalman_z_fast"],
    "Volatility": ["ewma_sd", "garch_sd", "volatility_surge", "garch_momentum"],
}


def past_z(spread, days):
    lagged = spread.shift()
    minimum = int(.8 * days)
    mu = lagged.rolling(days, min_periods=minimum).mean()
    sigma = lagged.rolling(days, min_periods=minimum).std().where(lambda v: v > 1e-5)
    return ((spread - mu) / sigma).clip(-6, 6)


def hedge_z(x, y, days):
    minimum = int(.8 * days)
    xp, yp = x.shift(), y.shift()
    xm = xp.rolling(days, min_periods=minimum).mean()
    ym = yp.rolling(days, min_periods=minimum).mean()
    vx = xp.rolling(days, min_periods=minimum).var().where(lambda v: v > 1e-10)
    vy = yp.rolling(days, min_periods=minimum).var()
    cov = xp.rolling(days, min_periods=minimum).cov(yp)
    beta = cov / vx
    resid = y - ym - beta * (x - xm)
    sd = np.sqrt((vy - beta * cov).where(lambda v: v > 1e-10))
    return (resid / sd).clip(-6, 6)


def pair_features(log_price, problems):
    features = {}
    for days in WINDOWS:
        source = {"ratio": {}, "hedge": {}}
        for bank, peer in permutations(log_price.columns, 2):
            clean = ~(problems[bank] | problems[peer])
            complete = log_price[[bank, peer]].notna().all(axis=1)
            y, x = (log_price[symbol].where(complete & clean) for symbol in (bank, peer))
            permitted = clean.rolling(days + 1).sum().eq(days + 1)
            source["ratio"][bank, peer] = past_z(y - x, days).where(permitted)
            source["hedge"][bank, peer] = hedge_z(x, y, days).where(permitted)
        for kind, scores in source.items():
            peerwise = pd.DataFrame(scores)
            for stat in ("mean", "std"):
                agg = {}
                for bank in log_price:
                    group = peerwise[bank]
                    summary = group.mean(axis=1) if stat == "mean" else group.std(axis=1)
                    agg[bank] = summary.where(group.count(axis=1).ge(3))
                features[f"{kind}{days}_{stat}"] = pd.DataFrame(agg)
    return features


def relative_price(log_price):
    # Prices enter the model only through differences or changes over time.
    return (log_price * len(log_price.columns) - log_price.sum(axis=1, skipna=False).to_numpy()[:, None]) / (
        len(log_price.columns) - 1
    )


def autoregression(relative, clear):
    past = relative.shift()
    mu = past.rolling(120, min_periods=96).mean()
    lag = past.shift()
    caps = {}
    for bank in relative:
        caps[bank] = past[bank].rolling(120, min_periods=96).corr(lag[bank]).clip(0, 1)
    rho = pd.DataFrame(caps).where(clear.rolling(122).sum().eq(122))
    return {"ar_forecast": (mu - relative) * (1 - rho.pow(60)), "ar_speed": 1 - rho}


def kalman(relative, clear):
    frame = relative.where(clear).to_numpy()
    axes = {"index": relative.index, "columns": relative.columns}
    output = {}
    for field, process in [("kalman_z_slow", .015), ("kalman_z_fast", .06)]:
        z = np.full(frame.shape, np.nan)
        for bank in range(frame.shape[1]):
            state = 0.0
            variance = 1.0
            age = 0
            for t, price in enumerate(frame[:, bank]):
                if not np.isfinite(price):
                    age = 0
                    continue
                if not age:
                    state = price
                    variance = 1.0
                prior = variance + process
                gain = prior / (prior + 1)
                if age >= 20:
                    z[t, bank] = price - state
                state += gain * (price - state)
                variance = (1 - gain) * prior
                age += 1
        innov = pd.DataFrame(z, **axes)
        output[field] = past_z(innov, 60)
    return output


def pca_features(ret):
    data = ret.to_numpy()
    residuals = np.full_like(data, np.nan)
    for t in range(120, len(data)):
        history = data[t-120:t]
        history = history[np.isfinite(history).all(axis=1)]
        if len(history) < 80 or not np.isfinite(data[t]).all():
            continue
        covariance = np.cov(history, rowvar=False)
        _, vectors = np.linalg.eigh(covariance)
        first = vectors[:, -1]
        centered = data[t] - history.mean(axis=0)
        residuals[t] = centered - (centered @ first) * first
    residual = pd.DataFrame(residuals, index=ret.index, columns=ret.columns)
    return {
        "pca_residual20": residual.rolling(20, min_periods=14).sum(),
        "pca_residual60": residual.rolling(60, min_periods=42).sum(),
        "pca_residual_risk": residual.rolling(60, min_periods=42).std(),
    }


def volatility_features(ret):
    square = ret.pow(2)
    ewma = np.sqrt(square.ewm(alpha=.06, min_periods=40, adjust=False).mean())
    anchors = square.shift().rolling(252, min_periods=175).mean()
    shock = square.to_numpy()
    long = anchors.to_numpy()
    variance = np.full(shock.shape, np.nan)
    for i in range(shock.shape[1]):
        current = np.nan
        for t in range(len(shock)):
            anchor, latest = long[t, i], shock[t, i]
            if np.isfinite(anchor) and np.isfinite(latest):
                current = anchor if not np.isfinite(current) else current
                current = .03 * anchor + .08 * latest + .89 * current
                variance[t, i] = current
    vol = np.sqrt(pd.DataFrame(variance, index=ret.index, columns=ret.columns)).where(lambda x: x > 1e-5)
    return {"ewma_sd": ewma, "garch_sd": vol,
            "volatility_surge": vol / np.sqrt(anchors.where(lambda x: x > 1e-10)),
            "garch_momentum": ret.rolling(60, min_periods=45).sum() / (vol * np.sqrt(60))}


def extra_features(prices, problems):
    log = np.log(prices)
    relative = relative_price(log)
    all_clear = ~problems.any(axis=1)
    clear = pd.DataFrame({bank: all_clear for bank in prices})
    ret = log.diff().mask(problems | problems.shift(1, fill_value=False))
    families = {
        **pair_features(log, problems),
        **autoregression(relative, clear),
        **kalman(relative, clear),
        **pca_features(ret),
        **volatility_features(ret),
    }
    for frame in families.values():
        frame.columns.name = "symbol"
    return pd.concat({name: table.stack(dropna=False) for name, table in families.items()}, axis=1).reset_index()
