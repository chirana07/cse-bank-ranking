import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import test from "node:test";

import {predict} from "../docs/static/ensemble_model.mjs";
import forecastAPI from "../api/predict.mjs";

const read = (file) => readFileSync(new URL("../" + file, import.meta.url), "utf8");
const html = read("docs/index.html");
const model = JSON.parse(html.match(/id="ensemble-model">([^<]+)<\/script>/)[1]);

test("GitHub Pages runs the exported model on all five saved scenarios", () => {
  assert.equal(model.snapshots.length, 5);
  assert.equal(model.trees.length, model.config.iterations);
  for (const sample of model.snapshots) {
    const result = predict(model, sample.bank, sample.inputs);
    assert.ok(Math.abs(result.score - sample.score) < 1e-10);
    assert.ok(Math.abs(sample.reference + sample.shap.reduce((a, b) => a + b, 0) - result.score) < 1e-10);
  }
});

test("edited feature values are scored and invalid inputs are rejected", () => {
  const sample = model.snapshots[0];
  const field = "trailing_rank_60";
  const bands = {...sample.inputs, [field]: sample.inputs[field] === 5 ? 1 : 5};
  assert.notEqual(predict(model, sample.bank, bands).score, sample.score);
  assert.throws(() => predict(model, sample.bank, {...bands, [field]: 0}), RangeError);
  assert.throws(() => predict(model, "UNKNOWN", bands), RangeError);
});

test("the cloud function scores each saved bank with the published ensemble", async () => {
  const endpoint = "https://example.com/api/predict";
  for (const sample of model.snapshots) {
    const response = forecastAPI.fetch(new Request(endpoint + "?bank=" + sample.bank));
    assert.equal(response.status, 200);
    assert.deepEqual(await response.json(), {
      bank: sample.bank,
      snapshot: model.snapshot,
      ...predict(model, sample.bank, sample.inputs),
    });
  }
  assert.equal(forecastAPI.fetch(new Request(endpoint)).status, 400);
  assert.equal(forecastAPI.fetch(new Request(endpoint + "?bank=UNKNOWN")).status, 400);
  assert.equal(forecastAPI.fetch(new Request(endpoint, {method: "POST"})).status, 405);
});

test("generated dashboard uses the current source assets", () => {
  for (const file of ["app.css", "ensemble.css", "ensemble_model.mjs", "ensemble_ui.mjs"]) {
    assert.equal(read("docs/static/" + file), read("static/" + file));
  }
  for (const file of ["app.css", "ensemble.css", "ensemble_ui.mjs"]) {
    const version = createHash("sha256").update(read("static/" + file)).digest("hex").slice(0, 10);
    assert.ok(html.includes("./static/" + file + "?v=" + version));
  }
  assert.match(html, /<form id="scenario">/);
  assert.match(html, /data\/published/);
  const navigation = html.match(/<nav[^>]*aria-label="Dashboard">([\s\S]*?)<\/nav>/)[1];
  const evaluation = html.match(/<section class="panel evidence-panel"([\s\S]*?)<\/section>/)[1];
  assert.doesNotMatch(navigation, /earlier-pls\.html/);
  assert.match(evaluation, /href="\.\/earlier-pls\.html">PLS study<\/a>/);
  assert.match(read("docs/earlier-pls.html"), /class="study-return" href="\.\/">.*Back to prediction<\/a>/);
  const form = html.match(/<form id="scenario">([\s\S]*?)<\/form>/)[1];
  const fields = [...form.matchAll(/<select [^>]*name="([^"]+)"/g)].map(([, field]) => field);
  assert.deepEqual(fields, ["bank"]);
  assert.match(form, /<button type="submit">Predict<\/button>/);
  assert.match(html, /<details class="score-details" hidden>/);
});

test("the saved comparison shows the scored winner and the weakest past bank", () => {
  const section = html.match(/<section class="panel picks-panel"[\s\S]*?<\/section>/)[0];
  const modelPick = [...model.snapshots].sort((a, b) => b.score - a.score)[0];
  const rulePick = model.snapshots.find((sample) => sample.inputs.trailing_rank_60 === 1);
  assert.ok(section.includes("<h3>Model</h3>\n        <p class=\"pick-name\">" + model.banks[modelPick.bank] + "</p>"));
  assert.ok(section.includes("<h3>Weakest recent performer</h3>\n        <p class=\"pick-name\">" + model.banks[rulePick.bank] + "</p>"));
});

test("hit rates lead with the percentage and show the actual count beside it", () => {
  const summary = html.match(/<p class="hit-summary">([\s\S]*?)<\/p>/)[1];
  assert.match(summary, /<strong>61\.4%<\/strong> <small class="hit-count">534\/870<\/small>/);
  assert.match(summary, /<strong>63\.9%<\/strong> <small class="hit-count">556\/870<\/small>/);
  assert.match(html, /<strong>70\.0%<\/strong> <small class="hit-count">14\/20<\/small>/);
  assert.match(html, /class="score-unit">of starting value<\/span>/);
});

test("history lists non-overlapping checkpoints from the first quarterly schedule", () => {
  const asset = read("docs/static/ensemble_replay.json");
  const replay = JSON.parse(asset);
  const version = createHash("sha256").update(asset).digest("hex").slice(0, 10);
  assert.ok(html.includes("./static/ensemble_replay.json?v=" + version));
  assert.match(html, /<select id="replay-date"/);

  const [header, ...training] = read("data/published/bank_outperformance.csv").trim().split(/\r?\n/);
  const columns = header.split(",");
  const byBankAndDate = new Map();
  for (const line of training) {
    const values = line.split(",");
    const row = Object.fromEntries(columns.map((column, index) => [column, values[index]]));
    byBankAndDate.set(row.date + ":" + row.symbol, row);
  }
  assert.equal(new Set(replay.map((row) => row.date)).size, replay.length);
  let previousMaturity = "";
  for (const row of replay) {
    assert.ok(previousMaturity <= row.date);
    assert.ok(["01", "04", "07", "10"].includes(row.date.slice(5, 7)));
    assert.ok(row.date < row.end);
    for (const method of ["model", "rule"]) {
      const pick = row[method];
      const actual = byBankAndDate.get(row.date + ":" + pick.bank);
      assert.equal(row.end, actual.target_end);
      assert.equal(pick.hit, actual.beat_peers === "1");
      assert.equal(pick.gap, Number((Number(actual.excess_band) * 0.025).toFixed(3)));
      if (method === "rule") assert.equal(actual.trailing_rank_60, "1");
      else previousMaturity = actual.matures;
    }
    assert.ok(Number.isFinite(row.model.score));
  }
  for (const line of read("reports/ensemble/quarterly.csv").trim().split(/\r?\n/).slice(1)) {
    const [name, phase, dates, hits] = line.split(",");
    const method = name === "CatBoost–PLS ensemble" ? "model" :
      name === "60-session laggard" ? "rule" : null;
    if (method === null || phase !== "1") continue;
    assert.equal(replay.length, Number(dates));
    assert.equal(replay.filter((row) => row[method].hit).length, Number(hits));
  }
});
