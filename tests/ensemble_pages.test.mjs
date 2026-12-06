import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";

import {predict} from "../docs/static/ensemble_model.mjs";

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

test("generated dashboard uses the current source assets", () => {
  for (const file of ["app.css", "ensemble.css", "ensemble_model.mjs", "ensemble_ui.mjs"]) {
    assert.equal(read("docs/static/" + file), read("static/" + file));
  }
  assert.match(html, /<form id="scenario">/);
  assert.match(html, /data\/published/);
  assert.match(html, /href="\.\/earlier-pls\.html">PLS study<\/a>/);
  assert.match(read("docs/earlier-pls.html"), /class="study-return" href="\.\/">.*Back to prediction<\/a>/);
  const advanced = html.match(/<details class="advanced-inputs">([\s\S]*?)<\/details>/);
  assert.match(advanced[1], /Edit the saved inputs/);
  assert.match(advanced[1], /name="trailing_rank_60"/);
  assert.ok(!html.slice(0, advanced.index).includes('name="trailing_rank_60"'));
  assert.match(html, /<details class="score-details" hidden>/);
});

test("the saved comparison shows the scored winner and the weakest past bank", () => {
  const section = html.match(/<section class="panel picks-panel"[\s\S]*?<\/section>/)[0];
  const modelPick = [...model.snapshots].sort((a, b) => b.score - a.score)[0];
  const rulePick = model.snapshots.find((sample) => sample.inputs.trailing_rank_60 === 1);
  assert.ok(section.includes("<h3>Model pick</h3>\n        <p class=\"pick-name\">" + model.banks[modelPick.bank] + "</p>"));
  assert.ok(section.includes("<h3>Simple rule pick</h3>\n        <p class=\"pick-name\">" + model.banks[rulePick.bank] + "</p>"));
});
