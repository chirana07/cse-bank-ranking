"""Evaluate all five predicted scores on the existing matched three-month backtest."""

import numpy as np
import pandas as pd

from research.long_horizon_validation.compare import EARLY, rolling_history
from research.three_month_improvement.run import trailing_expansion
from src.backtest import load_cases
from src.data import HERE, KEY, inputs
from src.models import LAGGARD
from src.ranking_metrics import by_date, errors

from .compare import BASIC, RICH, WORK, ridge_score

TUNED = "Core ridge · penalty 10"
ZERO = "Zero peer excess"


def forecasts(labels, features, dates):
    rows = features.loc[features.date.isin(dates)]
    chunks = []
    for month, block in rows.groupby(rows.date.dt.to_period("M")):
        cutoff = month.start_time
        history = rolling_history(labels.loc[labels.matures.lt(cutoff)], cutoff)
        assert history.matures.max() < cutoff <= block.date.min()
        for name, alpha in ((RICH, 100), (TUNED, 10)):
            chunks.append(block[KEY].assign(model=name, score=ridge_score(history, block, BASIC, alpha=alpha)))
    chunks.append(rows[KEY].assign(model=LAGGARD, score=-rows.return_60))
    return pd.concat(chunks, ignore_index=True)


def main():
    prices, volume, _, _, concerns, _ = inputs()
    extension = trailing_expansion(prices, volume, concerns)
    raw = load_cases("3 months")
    labels = raw.merge(extension, on=KEY, validate="one_to_one")
    features = pd.read_csv(HERE / "engineered_features.csv", parse_dates=["date"]).merge(
        extension, on=KEY, validate="one_to_one",
    )
    comparison = pd.read_csv(WORK / "matched_picks.csv", parse_dates=["date"])
    references = comparison.loc[comparison.model.isin([RICH, LAGGARD])]
    dates = references.loc[references.model.eq(RICH), ["date", "period"]]
    assert len(dates) == 2383 and dates.date.min() >= EARLY
    scores = forecasts(labels, features, dates.date).merge(dates, on="date", validate="many_to_one").merge(
        raw[KEY + ["peer_excess", "hit", "leader"]], on=KEY, validate="many_to_one",
    )
    assert scores.groupby(["model", "date"]).size().eq(5).all()
    assert np.isfinite(scores.score).all()
    output, ranks = [], []
    for (period, model), partition in scores.groupby(["period", "model"]):
        picked = by_date(partition)
        ranks.append(picked)
        row = {
            "period": period, "model": model, "dates": len(picked),
            "bank_predictions": len(partition), "peer_wins": int(picked.hit.sum()),
            "peer_hit_rate": picked.hit.mean(), "exact_winner_rate": picked.leader.mean(),
            "top_two_winner_rate": picked.top_two_has_winner.mean(),
            "mean_spearman": picked.rank_correlation.mean(),
            "mean_pick_excess_pp": 100 * picked.peer_excess.mean(),
            "mean_gap_to_winner_pp": 100 * picked.gap_to_best.mean(),
        }
        if model != LAGGARD:
            row.update(errors(partition))
        output.append(row)

    zero = scores.loc[scores.model.eq(TUNED)].assign(model=ZERO, score=0.0)
    for period, partition in zero.groupby("period"):
        output.append({"period": period, "model": ZERO, "dates": partition.date.nunique(),
                       "bank_predictions": len(partition), **errors(partition)})

    picks = pd.concat(ranks, ignore_index=True)
    matched = picks.merge(references, on=["date", "model"], suffixes=("", "_previous"), validate="one_to_one")
    assert len(matched) == len(references)
    assert matched.symbol.eq(matched.symbol_previous).all()
    np.testing.assert_allclose(matched.score, matched.score_previous, atol=1e-11, rtol=1e-10)
    blocks = pd.DataFrame(output)
    prior = pd.read_csv(WORK / "ablation_blocks.csv").query("model == @TUNED").set_index("period")
    pd.testing.assert_series_equal(
        blocks.loc[blocks.model.eq(TUNED)].set_index("period").peer_wins.astype(int), prior.wins, check_names=False,
    )

    tuned = scores.loc[scores.model.eq(TUNED)]
    chosen = picks.loc[picks.model.eq(TUNED)].groupby(["period", "symbol"]).agg(
        chosen_dates=("date", "size"), chosen_wins=("hit", "sum"),
    )
    banks = []
    for (period, symbol), partition in tuned.groupby(["period", "symbol"]):
        selected = chosen.reindex([(period, symbol)], fill_value=0).iloc[0]
        banks.append({"period": period, "symbol": symbol, "bank_predictions": len(partition),
                      **errors(partition), **selected.to_dict()})
    blocks.to_csv(WORK / "evaluation_blocks.csv", index=False, float_format="%.10g")
    pd.DataFrame(banks).to_csv(WORK / "evaluation_banks.csv", index=False, float_format="%.10g")
    print(blocks.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
