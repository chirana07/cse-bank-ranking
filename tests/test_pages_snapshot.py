"""Validate the published dashboard without needing any of the raw market data."""

import json
import unittest
from html.parser import HTMLParser
from pathlib import Path


class ExportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.inside_snapshot = False
        self.snapshot_parts = []
        self.assets = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "script":
            self.inside_snapshot = attributes.get("id") == "study-data"
            if "src" in attributes:
                self.assets.append(attributes["src"])
        if tag == "link" and attributes.get("rel") == "stylesheet":
            self.assets.append(attributes["href"])

    def handle_endtag(self, tag):
        if tag == "script":
            self.inside_snapshot = False

    def handle_data(self, data):
        if self.inside_snapshot:
            self.snapshot_parts.append(data)


class PublicSnapshotTests(unittest.TestCase):
    def test_pages_assets_and_explanations(self):
        root = Path(__file__).resolve().parents[1]
        output = root / "docs"
        parser = ExportParser()
        parser.feed((output / "earlier-pls.html").read_text(encoding="utf-8"))
        self.assertTrue((output / ".nojekyll").exists())
        self.assertEqual(parser.assets, ["./static/app.css", "./static/app.js"])
        for asset in parser.assets:
            self.assertEqual((output / asset).read_bytes(), (root / asset).read_bytes())

        snapshot = json.loads("".join(parser.snapshot_parts))
        self.assertEqual(snapshot["selected"]["horizon"], "3 months")
        self.assertEqual(len(snapshot["forecast"]["banks"]), 5)
        self.assertTrue(snapshot["replay"])
        for bank in snapshot["forecast"]["banks"]:
            self.assertNotIn("close", bank)
            score = bank["shap_reference"] + sum(feature["value"] for feature in bank["contributions"])
            self.assertAlmostEqual(score, bank["score"], places=10)
            self.assertAlmostEqual(bank["lime"]["score"], bank["score"], places=4)

        selected = snapshot["selected"]
        candidates = [
            block for block in snapshot["periods"] if block["model"] == selected["model"]
        ]
        self.assertEqual(sum(block["dates"] for block in candidates), selected["matched_dates"])
        self.assertEqual(candidates[-1]["hits"], selected["recent_hits"])
        diagnostics = snapshot["diagnostics"]
        yearly = [row for row in diagnostics["years"] if row["model"] == selected["model"]]
        grouped = [row for row in diagnostics["picks"] if row["model"] == selected["model"]]
        self.assertEqual(sum(row["dates"] for row in yearly), selected["recent_dates"])
        self.assertEqual(sum(row["hits"] for row in yearly), selected["recent_hits"])
        self.assertEqual(sum(row["picks"] for row in grouped), selected["recent_dates"])
        self.assertEqual({row["symbol"] for row in grouped}, {bank["symbol"] for bank in snapshot["forecast"]["banks"]})
        self.assertEqual(diagnostics["model_only_hits"] - diagnostics["benchmark_only_hits"],
                         selected["recent_hits"] - selected["recent_benchmark_hits"])


if __name__ == "__main__":
    unittest.main()
