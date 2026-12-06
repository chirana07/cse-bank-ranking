"""Isolated three-month improvement experiments on the frozen CSE panel."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.pipeline import make_pipeline

from research.long_horizon_validation.compare import (
    EARLY, MIDDLE, ROLLING_BANK, calendar_weights, contextual, metrics, rolling_history,
    standard_logistic, without_crossing_blocks,
)
from research.long_horizon_validation.split_adjusted import WORK as PRIOR
from src.backtest import load_cases, selected_rows
from src.data import PLS_EXTRA_FEATURES, trailing_expansion, FEATURES, HERE, KEY, inputs
from src.models import BANK, LAGGARD, SHORT_LAGGARD, pipeline

WORK = Path(__file__).resolve().parent
SHRUNK = "More shrinkage on bank identity"
RECENT = "18-month recency weighting"
BALANCED = "Balanced by origin quarter"
DIRECT = "Five-year direct logistic"
CONTEXT = "Five-year ridge with sector context"
BLEND = "Equal ridge and laggard ranks"
SWITCH = "Learned switch from ridge to laggard"
TRIALS = [SHRUNK, RECENT, BALANCED, DIRECT, CONTEXT, BLEND, SWITCH]
RICH = "Ridge with richer price and volume features"
ROBUST = "Huber with richer price and volume features"
STUMPS = "Boosted decision stumps with richer features"
FOLLOW_UP = [RICH, ROBUST, STUMPS]
EXTRA = PLS_EXTRA_FEATURES
GATE_FIELDS = ["score_gap", "ridge_edge_over_laggard", "laggard_edge_over_ridge",
               "sector_trend", "sector_spread", "sector_volatility"]


def extra_models(train, block):
    columns = [*FEATURES, *EXTRA]
    a = pipeline(BANK, columns)
    a.fit(train, train.peer_excess)
    b = make_pipeline(pipeline(BANK, columns).steps[0][1], HuberRegressor(alpha=.05, max_iter=800))
    b.fit(train, train.peer_excess)
    c = make_pipeline(pipeline(BANK, columns).steps[0][1], GradientBoostingClassifier(
        n_estimators=36, learning_rate=.05, max_depth=1, min_samples_leaf=75, random_state=19,
    ))
    c.fit(train, train.hit)
    return {RICH: a.predict(block), ROBUST: b.predict(block), STUMPS: c.predict_proba(block)[:, 1]}


def base_and_variants(features, labels):
    rows = features.loc[features.date.ge(EARLY)]
    variants = []
    boards = []
    for month, block in rows.groupby(rows.date.dt.to_period("M")):
        cutoff = month.start_time
        earlier = labels.loc[labels.matures.lt(cutoff)]
        recent = rolling_history(earlier, cutoff)
        assert recent.matures.max() < cutoff <= block.date.min()
        incumbent = pipeline(BANK, FEATURES)
        incumbent.fit(recent, recent.peer_excess)
        raw_scores = incumbent.predict(block)
        frame = block[[*KEY, "return_60", "peer_return_60", "volatility_60"]].copy()
        frame["ridge_score"] = raw_scores
        frame["short_rule_score"] = -block.return_5.fillna(np.inf)
        # Always record decision-board features before accessing the outcomes.
        boards.append(decision_board(frame).assign(cutoff=cutoff, latest_training_maturity=recent.matures.max()))
        scores = {}
        shrunk = pipeline(BANK, FEATURES)
        shrunk.set_params(columntransformer__transformer_weights={"bank": .5})
        shrunk.fit(recent, recent.peer_excess)
        scores[SHRUNK] = shrunk.predict(block)
        ages = (cutoff - recent.matures).dt.days.to_numpy()
        recent_weights = np.exp2(-ages / (1.5 * 365.25))
        for name, weight in [(RECENT, recent_weights / recent_weights.mean()),
                             (BALANCED, calendar_weights(recent, 3))]:
            weighted = pipeline(BANK, FEATURES)
            weighted.fit(recent, recent.peer_excess, ridge__sample_weight=weight)
            scores[name] = weighted.predict(block)
        direct = make_pipeline(pipeline(BANK, FEATURES).steps[0][1], LogisticRegression(C=.2, max_iter=600))
        direct.fit(recent, recent.hit)
        scores[DIRECT] = direct.predict_proba(block)[:, 1]
        rich = [*FEATURES, "rank_sector_trend", "rank_sector_dispersion"]
        context = pipeline(BANK, rich)
        context.fit(contextual(recent), recent.peer_excess)
        scores[CONTEXT] = context.predict(contextual(block))
        rank = frame.assign(laggard_score=-frame.return_60).groupby("date")[["ridge_score", "laggard_score"]].rank()
        scores[BLEND] = rank.sum(axis=1) + .01 * rank.ridge_score
        scores.update(extra_models(recent, block))
        for name, score in scores.items():
            variants.append(selected_rows(block, score, name).assign(
                cutoff=cutoff, latest_training_maturity=recent.matures.max(),
            ))
    return (pd.concat(variants).sort_values(["date", "model"]), pd.concat(boards).sort_values("date"))


def decision_board(frame):
    order = frame.sort_values(["date", "ridge_score", "symbol"], ascending=[True, False, True])
    laggards = frame.sort_values(["date", "return_60", "symbol"])
    top = order.drop_duplicates("date").set_index("date")
    second = order.loc[order.groupby("date").cumcount().eq(1)].set_index("date")
    weakest = laggards.drop_duplicates("date").set_index("date")
    short = frame.sort_values(["date", "short_rule_score", "symbol"],
                              ascending=[True, False, True]).drop_duplicates("date").set_index("date")
    by_date = frame.groupby("date")
    return pd.DataFrame({
        "ridge_symbol": top.symbol, "laggard_symbol": weakest.symbol, "short_symbol": short.symbol,
        "ridge_score": top.ridge_score, "score_gap": top.ridge_score - second.ridge_score,
        "ridge_edge_over_laggard": top.ridge_score - weakest.ridge_score,
        "laggard_edge_over_ridge": top.return_60 - weakest.return_60,
        "sector_trend": top.peer_return_60,
        "sector_spread": by_date.return_60.max() - by_date.return_60.min(),
        "sector_volatility": by_date.volatility_60.median(),
    }).reset_index()


def add_outcome(board, label):
    outcome = label.set_index(KEY)
    result = board.copy()
    for method in ("ridge", "laggard", "short"):
        idx = pd.MultiIndex.from_arrays([board.date, board[f"{method}_symbol"]], names=KEY)
        result[f"{method}_hit"] = outcome.hit.reindex(idx).to_numpy()
    end = label.drop_duplicates("date").set_index("date").matures
    result["matures"] = result.date.map(end)
    return result


def switches(known, labels):
    board = add_outcome(known, labels)
    past_decisive = board.loc[board.ridge_hit.notna() & board.ridge_hit.ne(board.laggard_hit)]
    output = []
    for cutoff, block in board.groupby("cutoff"):
        fit = past_decisive.loc[past_decisive.matures.lt(cutoff)]
        picks = block.ridge_symbol.copy()
        switch_probability = np.full(len(block), np.nan)
        if len(fit) >= 60 and fit.laggard_hit.nunique() == 2:
            assert fit.matures.max() < cutoff <= block.date.min()
            gate = standard_logistic(c=.1)
            gate.fit(fit[GATE_FIELDS], fit.laggard_hit.astype(bool))
            switch_probability = gate.predict_proba(block[GATE_FIELDS])[:, 1]
            switch = (switch_probability >= .65) & block.ridge_symbol.ne(block.laggard_symbol)
            picks.loc[switch] = block.loc[switch, "laggard_symbol"]
        output.append(block.assign(
            model=SWITCH, symbol=picks, score=switch_probability, gate_training_dates=len(fit),
            gate_latest_maturity=fit.matures.max(),
        )[KEY + ["cutoff", "latest_training_maturity", "gate_training_dates", "gate_latest_maturity",
                 "model", "score"]])
    return pd.concat(output, ignore_index=True)


def selection_coverage(board):
    output = []
    for cutoff, block in board.groupby("cutoff"):
        earlier = board.loc[board.date.lt(cutoff) & board.date.ge(cutoff - pd.DateOffset(years=2))]
        ready = len(earlier) >= 60
        threshold = earlier.score_gap.median() if ready else np.nan
        output.append(block.assign(gap_threshold=threshold, use=block.score_gap.ge(threshold)))
    return pd.concat(output, ignore_index=True)


def summarize(board, variants, labels):
    fields = [*KEY, "hit", "matures", "peer_excess", "target_end"]
    all_scored = variants.merge(labels[fields], on=KEY, how="left", validate="many_to_one")
    all_scored = without_crossing_blocks(all_scored)
    original = pd.read_csv(PRIOR / "three_month_predictions.csv", parse_dates=["date", "matures", "target_end"])
    references = original.loc[original.model.isin([ROLLING_BANK, LAGGARD, SHORT_LAGGARD])]
    check = board.merge(references.loc[references.model.eq(ROLLING_BANK), KEY + ["score"]].rename(
        columns={"symbol": "ridge_symbol"},
    ), on=["date", "ridge_symbol"], validate="one_to_one")
    assert len(check) == 2383
    np.testing.assert_allclose(check.ridge_score, check.score, rtol=1e-10, atol=1e-11)
    shared = set(references.loc[references.model.eq(ROLLING_BANK), "date"])
    assert all_scored.groupby("model").date.agg(set).map(lambda dates: dates == shared).all()
    joined = pd.concat([references, all_scored], ignore_index=True).drop(
        columns=["laggard_hit", "laggard_symbol", "added_win", "lost_win", "changed_pick"], errors="ignore",
    )
    main = joined.loc[joined.model.eq(ROLLING_BANK), ["date", "hit", "symbol"]].rename(
        columns={"hit": "incumbent_hit", "symbol": "incumbent_symbol"},
    )
    joined = joined.merge(main, on="date", validate="many_to_one")
    joined["hit"] = joined.hit.astype(bool)
    joined["incumbent_hit"] = joined.incumbent_hit.astype(bool)
    joined["added_win"] = joined.hit & ~joined.incumbent_hit
    joined["lost_win"] = ~joined.hit & joined.incumbent_hit
    joined["changed_pick"] = joined.symbol.ne(joined.incumbent_symbol)
    joined["year"] = joined.date.dt.year
    annual = metrics(joined, ["period", "year", "model"])
    blocks = annual.groupby(["period", "model"], as_index=False).agg(
        dates=("dates", "sum"), wins=("wins", "sum"), equal_year_win=("rate", "mean"),
        equal_year_excess=("avg_excess_return", "mean"), gains=("gained", "sum"),
        losses=("lost", "sum"), changed_picks=("changed_picks", "sum"),
    )
    schedule = pd.read_csv(PRIOR / "three_month_scheduled_origins.csv", parse_dates=["date"])
    scheduled = schedule.merge(joined, on="date", validate="one_to_many")
    sparse = metrics(scheduled.loc[scheduled.date.ge(MIDDLE)], ["phase", "model"])
    year = blocks.pivot(index="model", columns="period", values="equal_year_win")
    consistent = []
    for name in [*TRIALS, *FOLLOW_UP]:
        phase = sparse.loc[sparse.model.eq(name)]
        if year.loc[name].gt(year.loc[ROLLING_BANK]).all() and phase.gained.gt(phase.lost).sum() >= 2:
            consistent.append(name)
    development = blocks.loc[blocks.period.eq("2012–2018") & blocks.model.isin(TRIALS)]
    champion = development.sort_values(["equal_year_win", "model"], ascending=[False, True]).model.iloc[0]

    coverage = selection_coverage(board)
    chosen = joined.loc[joined.model.isin([ROLLING_BANK, LAGGARD, SHORT_LAGGARD])].merge(
        coverage[["date", "use", "gap_threshold"]], on="date", validate="many_to_one",
    )
    periods = chosen.groupby(["period", "model"], as_index=False).agg(
        available=("date", "size"), selected=("use", "sum"),
    )
    selective = metrics(chosen.loc[chosen.use], ["period", "model", "year"]).groupby(
        ["period", "model"], as_index=False,
    ).agg(selected_wins=("wins", "sum"), equal_year_selected_win=("rate", "mean"))
    selective = periods.merge(selective, on=["period", "model"], how="left", validate="one_to_one")
    selective["coverage"] = selective.selected / selective.available
    for file, table in {"predictions": joined, "yearly_scores": annual, "block_scores": blocks,
                        "scheduled_scores": sparse, "selective_results": selective,
                        "origin_decisions": coverage}.items():
        table.to_csv(WORK / f"{file}.csv", index=False, float_format="%.12g")

    print("Development-selected:", champion, flush=True)
    print("Passes all promotion checks:", consistent, flush=True)
    print(year.round(4).to_string(), flush=True)
    print(sparse.pivot(index="model", columns="phase", values="wins").to_string(), flush=True)
    print(selective.round(4).to_string(index=False), flush=True)


def main():
    labels = load_cases("3 months")
    features = pd.read_csv(HERE / "engineered_features.csv", parse_dates=["date"])
    prices, volume, _, _, problem, _ = inputs()
    expansion = trailing_expansion(prices, volume, problem)
    features = features.merge(expansion, on=KEY, validate="one_to_one")
    labels = labels.merge(expansion, on=KEY, validate="one_to_one")
    variants, board = base_and_variants(features, labels)
    gate = switches(board, labels)
    assert gate.loc[gate.gate_latest_maturity.notna(), "gate_latest_maturity"].lt(
        gate.loc[gate.gate_latest_maturity.notna(), "cutoff"],
    ).all()
    summarize(board, pd.concat([variants, gate], ignore_index=True), labels)


if __name__ == "__main__":
    main()
