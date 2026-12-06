"""Pair model and benchmark outcomes and select a candidate for the local demo."""

import json

import numpy as np
import pandas as pd

from src.backtest import OUTPUT, stem
from src.data import HERE, HORIZONS, ROOT
from src.models import CHECK, MODELS, RIDGE, RULES, XAI

REPORTS = ROOT / "reports"


def macro(picks):
    return picks.groupby("year").hit.mean().mean()


def disjoint_count(frame):
    frame = frame[["date", "target_end"]].drop_duplicates().sort_values("target_end")
    next_origin = pd.Timestamp.min
    count = 0
    for row in frame.itertuples(index=False):
        if row.date >= next_origin:
            count += 1
            next_origin = row.target_end
    return count


def decision_schedules(available, duration, calendar):
    """Select forecast origins without inspecting prices after those dates."""
    available = pd.DatetimeIndex(available).unique().sort_values()
    periods = []
    if isinstance(duration, int):
        market_positions = calendar.get_indexer(available)
        for phase, offset in enumerate(dict.fromkeys([0, duration // 3, 2 * duration // 3]), 1):
            next_position = market_positions[0] + offset
            for date, position in zip(available, market_positions):
                if position >= next_position:
                    periods.append((phase, date))
                    next_position = position + duration
    else:
        for phase in range(duration.months):
            phase_dates = available[(available.month - 1) % duration.months == phase]
            next_date = pd.Timestamp.min
            for date in phase_dates:
                if date >= next_date:
                    periods.append((phase + 1, date))
                    next_date = date + duration
    return pd.DataFrame(periods, columns=["phase", "date"])


def paired_schedule(schedules, picks, baseline):
    hits = picks.pivot(index="date", columns="model", values="hit")
    plotted = schedules.merge(hits.reset_index(), on="date", how="left", validate="one_to_one")
    table = []
    for phase, block in plotted.groupby("phase"):
        observed = block.loc[block[baseline].notna()]
        for name in MODELS:
            n = len(observed)
            table.append({
                "phase": int(phase), "model": name, "scheduled": len(block), "scored": n,
                "wins": int(observed[name].sum()), "rule_wins": int(observed[baseline].sum()),
                "lift": float((observed[name].mean() - observed[baseline].mean()) if n else 0),
            })
    return pd.DataFrame(table)


def candidates(horizon, duration, calendar):
    raw = pd.read_csv(OUTPUT / f"{stem(horizon)}.csv",
                      parse_dates=["date", "target_end", "matures", "cutoff", "latest_training_end"])
    assert raw.latest_training_end.lt(raw.cutoff).all() and raw.cutoff.le(raw.date).all()
    assert raw.groupby("date").model.nunique().eq(len(MODELS) + len(RULES)).all()
    observed = raw.loc[raw.hit.notna() & ((raw.date >= CHECK) | (raw.matures < CHECK))].copy()
    observed["hit"] = observed.hit.astype(bool)
    observed["leader"] = observed.leader.astype(bool)
    observed["year"] = observed.date.dt.year
    early = observed.loc[observed.date.lt(CHECK)]
    later = observed.loc[observed.date.ge(CHECK)]
    baseline = max(RULES, key=lambda name: macro(early.loc[early.model.eq(name)]) if len(early) else 0)
    early_rule = macro(early.loc[early.model.eq(baseline)])
    later_rule = macro(later.loc[later.model.eq(baseline)])
    best_later_rule = max(RULES, key=lambda name: macro(later.loc[later.model.eq(name)]))
    best_later_rate = macro(later.loc[later.model.eq(best_later_rule)])
    schedule = decision_schedules(raw.loc[raw.date.ge(CHECK), "date"], duration, calendar)
    phases = paired_schedule(schedule, later, best_later_rule).assign(horizon=horizon, benchmark=best_later_rule)
    comparison = []
    for name in MODELS:
        history = early.loc[early.model.eq(name)]
        recent = later.loc[later.model.eq(name)]
        values = phases.loc[phases.model.eq(name) & phases.scored.ge(4), "lift"]
        early_rate, later_rate = macro(history), macro(recent)
        schedule_lift = values.median() if len(values) else np.nan
        early_delta, later_delta = early_rate - early_rule, later_rate - best_later_rate
        recent_nonoverlap = disjoint_count(recent)
        # A tie in some schedules is acceptable, but the median cannot favor the rule
        # and the model has to win at least one schedule as well as both date cohorts.
        consistent = bool(early_delta > 0 and later_delta > 0 and schedule_lift >= 0 and values.gt(0).any()
                          and recent_nonoverlap >= 6 and disjoint_count(history) >= 4 and len(values) >= 2)
        fixed_rule = later.loc[later.model.eq(best_later_rule), ["date", "symbol", "hit"]]
        matched = recent.merge(fixed_rule, on="date", suffixes=("", "_rule"), validate="one_to_one")
        comparison.append({
            "horizon": horizon, "model": name, "benchmark": baseline,
            "earlier_dates": len(history), "earlier_peer_win": early_rate, "earlier_rule_win": early_rule,
            "earlier_lift": early_delta, "recent_dates": len(recent), "recent_wins": int(recent.hit.sum()),
            "recent_peer_win": later_rate, "recent_rule_win": later_rule,
            "recent_rule_wins": int(later.loc[later.model.eq(baseline), "hit"].sum()),
            "strongest_recent_rule": best_later_rule, "strongest_recent_rule_win": best_later_rate,
            "recent_lift": later_delta, "recent_exact_leader": recent.groupby("year").leader.mean().mean(),
            "strongest_recent_rule_wins": int(matched.hit_rule.sum()),
            "changed_picks": int(matched.symbol.ne(matched.symbol_rule).sum()),
            "added_wins": int((matched.hit & ~matched.hit_rule).sum()),
            "lost_wins": int((~matched.hit & matched.hit_rule).sum()),
            "recent_mean_peer_excess": recent.groupby("year").peer_excess.mean().mean(),
            "recent_nonoverlap": recent_nonoverlap, "earlier_nonoverlap": disjoint_count(history),
            "phase_median_lift": schedule_lift, "phase_positive": int(values.gt(0).sum()),
            "phase_count": len(values), "phase_tied": int(values.eq(0).sum()), "consistent": consistent,
            "worst_lift": min(early_delta, later_delta, schedule_lift) if pd.notna(schedule_lift) else np.nan,
        })
    return pd.DataFrame(comparison), phases


def write_report():
    REPORTS.mkdir(exist_ok=True)
    calendar = pd.DatetimeIndex(pd.read_csv(HERE / "calendar.csv", parse_dates=["date"]).date)
    results = [candidates(name, duration, calendar) for name, duration in HORIZONS.items()]
    scores = pd.concat([entry[0] for entry in results], ignore_index=True)
    phases = pd.concat([entry[1] for entry in results], ignore_index=True)
    ranked = scores.sort_values(
        ["consistent", "worst_lift", "recent_lift", "recent_dates"], ascending=False, na_position="last",
    )
    shortlist = ranked.drop_duplicates("horizon")
    winner = shortlist.iloc[0]
    selected_horizon = winner.horizon
    xai = scores.loc[scores.horizon.eq(selected_horizon) & scores.model.isin([RIDGE, XAI])]
    summary = {
        "selected": json.loads(winner.to_json()),
        "comparison": json.loads(shortlist.sort_index().to_json(orient="records")),
        "xai": json.loads(xai.to_json(orient="records")),
        "decision": "Historical edge over the benchmark" if winner.consistent else
                    "Research candidate with mixed evidence",
    }
    scores.to_csv(REPORTS / "all_models.csv", index=False, float_format="%.12g")
    phases.to_csv(REPORTS / "scheduled_scores.csv", index=False, float_format="%.12g")
    shortlist.to_csv(REPORTS / "horizon_comparison.csv", index=False, float_format="%.12g")
    (REPORTS / "selection.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    fields = ["horizon", "model", "earlier_peer_win", "earlier_rule_win", "recent_peer_win",
              "strongest_recent_rule_win", "phase_positive", "phase_count", "consistent"]
    print(shortlist[fields].round(4).to_string(index=False))
    print("Selected:", winner.horizon, "/", winner.model)


if __name__ == "__main__":
    write_report()
