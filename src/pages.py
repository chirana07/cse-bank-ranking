"""Export the trained CatBoost and PLS models for interactive GitHub Pages inference."""

import csv
import json
from datetime import date
from hashlib import sha256
from shutil import copyfile

from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.data import ROOT
from src.dataset_release import BAND_SIZE, BANKS, COLUMNS, RANK, TRAINING_CSV
from src.ensemble import ARTIFACTS, CATBOOST, HYBRID, LAGGARD, PERIODS, PLS, REPORTS

LABELS = {RANK: "60-session return rank", **{field: details[2] for field, details in COLUMNS.items()}}


def csv_rows(name):
    with (REPORTS / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def model_bundle():
    summary = json.loads((ARTIFACTS / "summary.json").read_text())
    native = json.loads((ARTIFACTS / "catboost.json").read_text())
    feature_order = {item["feature_index"]: item["flat_feature_index"]
                     for item in native["features_info"]["float_features"]}
    trees = []
    for source in native["oblivious_trees"]:
        splits = source["splits"] or []
        assert all(split["split_type"] == "FloatFeature" for split in splits)
        assert len(source["leaf_values"]) == 2 ** len(splits)
        trees.append({"splits": [[feature_order[s["float_feature_index"]], s["border"]] for s in splits],
                      "leaves": source["leaf_values"]})
    scale, (bias,) = native["scale_and_bias"]
    return {**summary, "banks": BANKS, "labels": LABELS, "scale": scale, "bias": bias, "trees": trees}


def replay_rows():
    with TRAINING_CSV.open(newline="") as stream:
        outcome_dates = {(row["date"], row["symbol"]): row["target_end"]
                         for row in csv.DictReader(stream)}
    picks = csv_rows("picks")
    ensemble = {row["date"]: row for row in picks if row["model"] == HYBRID}
    rules = {row["date"]: row for row in picks if row["model"] == LAGGARD}
    assert ensemble and ensemble.keys() == rules.keys()
    rows = []
    for day, pick in sorted(ensemble.items()):
        rule = rules[day]
        end = outcome_dates[day, pick["symbol"]]
        assert end == outcome_dates[day, rule["symbol"]]
        rows.append({
            "date": day, "end": end, "period": pick["period"],
            "model": {"bank": pick["symbol"], "score": float(pick["score"]),
                      "gap": round(int(pick["excess_band"]) * BAND_SIZE, 3),
                      "hit": pick["beat_peers"] == "1"},
            "rule": {"bank": rule["symbol"], "gap": round(int(rule["excess_band"]) * BAND_SIZE, 3),
                     "hit": rule["beat_peers"] == "1"},
        })
    return rows


def export_site():
    if not (ARTIFACTS / "summary.json").is_file():
        raise SystemExit("Run make repro before exporting the site.")
    model = model_bundle()
    evidence = csv_rows("periods")
    metrics = csv_rows("metrics")
    quarter = csv_rows("quarterly")
    comparison = []
    for name in (HYBRID, CATBOOST, PLS, LAGGARD):
        recent = next(row for row in metrics if row["model"] == name and row["period"] == PERIODS[-1])
        cells = [next(row for row in evidence if row["model"] == name and row["period"] == period)
                 for period in PERIODS]
        label = "Weakest recent performer" if name == LAGGARD else name
        comparison.append({"model": label, "periods": cells, "recent": recent,
                           "quarters": [r for r in quarter if r["model"] == name]})
    output = ROOT / "docs"
    assets = output / "static"
    assets.mkdir(parents=True, exist_ok=True)
    asset_versions = {}
    for name in ("app.css", "app.js", "ensemble.css", "ensemble_ui.mjs", "ensemble_model.mjs"):
        source = ROOT / "static" / name
        copyfile(source, assets / name)
        asset_versions[name] = sha256(source.read_bytes()).hexdigest()[:10]
    replay = assets / "ensemble_replay.json"
    entries = (json.dumps(row, separators=(",", ":")) for row in replay_rows())
    replay.write_text("[\n" + ",\n".join(entries) + "\n]\n", encoding="utf-8")
    asset_versions[replay.name] = sha256(replay.read_bytes()).hexdigest()[:10]
    env = Environment(
        loader=FileSystemLoader(ROOT / "templates"), autoescape=select_autoescape(),
        trim_blocks=True, lstrip_blocks=True,
    )
    snapshot_label = date.fromisoformat(model["snapshot"]).strftime("%d %B %Y").lstrip("0")
    html = env.get_template("ensemble.html").render(
        model={**model, "snapshot_label": snapshot_label}, model_rows=comparison,
        periods=PERIODS, rank=RANK, asset_versions=asset_versions,
    )
    (output / "index.html").write_text(html, encoding="utf-8")
    (output / ".nojekyll").touch()
    print(f"Exported interactive GitHub Pages model for {model['snapshot']}.")


if __name__ == "__main__":
    export_site()
