"""Train and score every dated horizon using matured history only."""

import numpy as np
import pandas as pd

from src.data import HERE, HORIZONS, KEY, ROOT
from src.models import (
    EVALUATION, MIN_SHORT_DATES, MODELS, RIDGE, SHORT_HISTORY, TREE, XAI,
    fit, rules, score, training_for,
)

OUTPUT = ROOT / "data/backtest"


def stem(horizon):
    return horizon.replace(" ", "_")


def load_cases(horizon):
    return pd.read_csv(HERE / f"{stem(horizon)}_labels.csv", parse_dates=["date", "matures", "target_end"])


def selected_rows(frame, scores, name):
    table = frame[KEY + ["return_60"]].copy()
    table["score"] = np.asarray(scores)
    if name == TREE:
        table = table.sort_values(["score", "return_60", "symbol"], ascending=[False, True, True])
    else:
        table = table.sort_values(["score", "symbol"], ascending=[False, True])
    return table.drop_duplicates("date")[KEY + ["score"]].assign(model=name)


def backtest(features, labels):
    eligible = features.loc[features.date.ge(EVALUATION)]
    result = []
    for month, block in eligible.groupby(eligible.date.dt.to_period("M")):
        cutoff = month.start_time
        history = labels.loc[labels.matures.lt(cutoff)]
        if history.loc[history.date.ge(SHORT_HISTORY), "date"].nunique() < MIN_SHORT_DATES:
            continue
        assert history.matures.max() < cutoff <= block.date.min()
        scores = rules(history, block)
        recent_ridge = fit(RIDGE, history, cutoff)
        for name in MODELS:
            model = recent_ridge if name == RIDGE else fit(name, history, cutoff, full_ridge=recent_ridge)
            scores[name] = score(model, name, block)
        for name, values in scores.items():
            training = training_for(history, name)
            result.append(selected_rows(block, values, name).assign(
                train_dates=training.date.nunique(), latest_training_end=training.matures.max(), cutoff=cutoff,
            ))
    picked = pd.concat(result, ignore_index=True).sort_values(["date", "model"])
    outcome_columns = KEY + ["target_end", "matures", "peer_excess", "future_return", "hit", "strict", "leader"]
    return picked.merge(labels[outcome_columns], on=KEY, how="left", validate="many_to_one")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(HERE / "engineered_features.csv", parse_dates=["date"])
    for horizon in HORIZONS:
        predicted = backtest(features, load_cases(horizon))
        predicted.to_csv(OUTPUT / f"{stem(horizon)}.csv", index=False, float_format="%.12g")
        print(horizon, "first forecast", predicted.date.min().date(), "scored",
              predicted.loc[predicted.hit.notna(), "date"].nunique(), flush=True)


if __name__ == "__main__":
    main()
