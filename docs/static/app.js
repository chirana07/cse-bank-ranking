"use strict";

const data = JSON.parse(document.getElementById("study-data").textContent);
const { forecast, selected } = data;
const element = (id) => document.getElementById(id);
const percent = (value, digits = 1) => value === null || !Number.isFinite(value) ? "—" : (100 * value).toFixed(digits) + "%";
const signed = (value, digits = 2) => (value > 0 ? "+" : "") + percent(value, digits);
const day = (value) => new Intl.DateTimeFormat("en-GB", {
  day: "numeric", month: "short", year: "numeric", timeZone: "UTC",
}).format(new Date(value));
const tone = (value) => value < 0 ? "loss" : "gain";

function node(tag, text, css) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (css) item.className = css;
  return item;
}

const selectors = [...document.querySelectorAll("nav [data-section]")];
const sections = [...document.querySelectorAll("main .page")];

function showSection(moveFocus = false) {
  const wanted = window.location.hash.slice(1);
  const key = sections.some((section) => section.id === wanted) ? wanted : "forecast";
  for (const section of sections) section.hidden = section.id !== key;
  for (const link of selectors) {
    if (link.dataset.section === key) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (moveFocus) element(key).querySelector("h1").focus({ preventScroll: true });
}

window.addEventListener("hashchange", () => showSection(true));
document.querySelector(".skip-link").addEventListener("click", (event) => {
  event.preventDefault();
  document.querySelector(".page:not([hidden]) h1").focus();
});
showSection();
element("snapshot-end").textContent = day(forecast.snapshot_end);
element("origin").textContent = day(forecast.origin);
element("top-score").textContent = signed(forecast.banks[0].score);

const selectedBank = element("bank-select");
const explainMethod = element("explain-method");
const bankButtons = new Map();
for (const [index, bank] of forecast.banks.entries()) {
  const option = node("option", bank.symbol + " · " + bank.name);
  option.value = bank.symbol;
  selectedBank.append(option);
  const row = node("tr");
  const button = node("button");
  button.type = "button";
  button.setAttribute("aria-controls", "explanation");
  const position = node("span", String(index + 1).padStart(2, "0"), "rank-position");
  position.setAttribute("aria-hidden", "true");
  const name = node("span", undefined, "bank-identity");
  name.append(node("strong", bank.symbol), node("span", bank.name, "bank-name"));
  button.append(position, name);
  button.addEventListener("click", () => {
    selectedBank.value = bank.symbol;
    showExplanation();
  });
  bankButtons.set(bank.symbol, button);
  const identity = node("td");
  identity.append(button);
  row.append(identity);
  if (Number.isFinite(bank.close)) row.append(node("td", bank.close.toFixed(2), "value"));
  const scoreCell = node("td");
  scoreCell.append(node("span", signed(bank.score), "score-chip " + tone(bank.score)));
  row.append(node("td", signed(bank.return_60, 1), "value " + tone(bank.return_60)), scoreCell);
  element("ranking-table").append(row);
}

function shapValue(value, reference = false) {
  const rounded = Number((100 * value).toFixed(2));
  const sign = rounded > 0 && !reference ? "+" : "";
  return sign + rounded.toFixed(2) + (reference ? "%" : " pp");
}

function showExplanation() {
  const bank = forecast.banks.find((entry) => entry.symbol === selectedBank.value);
  const destination = element("explanation");
  destination.replaceChildren();
  for (const [symbol, button] of bankButtons) button.setAttribute("aria-pressed", String(symbol === bank.symbol));
  const isLime = explainMethod.querySelector(":checked").value === "lime";
  const parts = isLime ? bank.lime.weights : bank.contributions;
  const equation = node("div", undefined, "shap-equation");
  if (isLime) {
    equation.append(node("strong", "LIME estimate " + signed(bank.lime.score)),
      node("span", "PLS score " + signed(bank.score) + " · Local fit R² " + bank.lime.r2.toFixed(3)));
  } else {
    equation.append(node("strong", "Reference model output " + shapValue(bank.shap_reference, true)),
      node("span", "Add the SHAP contributions to this reference to get the bank’s score."));
  }
  destination.append(equation);
  const scale = Math.max(...parts.map((part) => Math.abs(part.value)), .0001);

  function factor(part) {
    const line = node("div", undefined, "factor");
    const center = node("div", undefined, "factor-axis");
    center.setAttribute("aria-hidden", "true");
    const fill = node("span", undefined, "factor-fill " + tone(part.value));
    fill.style.width = (50 * Math.abs(part.value) / scale).toFixed(2) + "%";
    center.append(fill);
    line.append(node("span", part.label), center,
      node("span", shapValue(part.value), "factor-value " + tone(part.value)));
    return line;
  }

  for (const part of parts.slice(0, 6)) destination.append(factor(part));
  if (parts.length > 6) {
    const details = node("details");
    details.append(node("summary", "Show all inputs"));
    for (const part of parts.slice(6)) details.append(factor(part));
    destination.append(details);
  }
  const note = isLime
    ? "Each LIME weight estimates the score change for a one-standard-deviation increase near this bank’s record. Bank identity is held fixed."
    : "pp means percentage points. The contributions describe how the model calculated this score.";
  destination.append(node("p", note, "small-note"));
}

selectedBank.addEventListener("change", showExplanation);
explainMethod.addEventListener("change", showExplanation);
showExplanation();

function metric(label, value, note) {
  const card = node("div", undefined, "metric-card");
  const primary = node("p", undefined, "overview-value");
  primary.append(value);
  card.append(node("p", label, "meta"), primary, node("p", note, "subtext"));
  return card;
}

function hitRate(hits, dates) {
  const value = node("span", undefined, "hit-rate");
  value.append(node("strong", percent(hits / dates)), node("small", hits + "/" + dates, "hit-count"));
  return value;
}

element("model-metrics").append(
  metric("Recent model hit rate", hitRate(selected.recent_hits, selected.recent_dates),
    percent(selected.recent_equal_year_hit_rate) + " with equal year weight"),
  metric("Recent benchmark hit rate", hitRate(selected.recent_benchmark_hits, selected.recent_dates),
    percent(selected.recent_benchmark_equal_year_hit_rate) + " with equal year weight"),
  metric("Quarterly schedules won", selected.quarterly_wins + " of " + selected.quarterly_schedules,
    "Compared with the 60-session laggard"),
);

function chartTracks(target, groups) {
  const section = element(target);
  for (const { label, subtitle, series } of groups) {
    const group = node("div", undefined, "chart-group");
    const heading = node("div", undefined, "chart-heading");
    heading.append(node("strong", label));
    if (subtitle) heading.append(node("span", subtitle));
    group.append(heading);
    for (const { name, count, total, css } of series) {
      const row = node("div", undefined, "chart-row");
      const track = node("span", undefined, "chart-track");
      const bar = node("span", undefined, "chart-fill " + css);
      track.setAttribute("aria-hidden", "true");
      bar.style.width = (100 * count / total).toFixed(2) + "%";
      track.append(bar);
      row.append(node("span", name), track, node("span", percent(count / total), "value chart-rate"));
      group.append(row);
    }
    section.append(group);
  }
}

const { years, picks, model_only_hits: modelOnly, benchmark_only_hits: benchmarkOnly } = data.diagnostics;
const chartSeries = (model, count, total) => ({
  count, total, name: model === selected.model ? "PLS + SHAP" : "Laggard",
  css: model === selected.model ? "chart-model" : "chart-rule",
});
const models = [selected.model, selected.benchmark];
chartTracks("year-chart", Array.from(new Set(years.map((row) => row.year)), (year) => {
  const matching = models.map((model) => years.find((row) => row.year === year && row.model === model));
  return { label: String(year), subtitle: matching[0].dates + " dates",
    series: matching.map((row) => chartSeries(row.model, row.hits, row.dates)) };
}));
element("year-chart").append(node("p", modelOnly + " model-only hits and " + benchmarkOnly +
  " laggard-only hits over " + selected.recent_dates + " matched recent dates.", "small-note"));

chartTracks("pick-chart", Array.from(new Set(picks.map((row) => row.symbol)), (symbol) => {
  const matching = models.map((model) => picks.find((row) => row.symbol === symbol && row.model === model));
  return { label: symbol, series: matching.map((row) => chartSeries(row.model, row.picks, row.dates)) };
}));
const biggest = picks.filter((row) => row.model === selected.model).reduce((a, b) => a.picks > b.picks ? a : b);
element("pick-chart").append(node("p", biggest.symbol + " accounted for " + biggest.picks + " of " +
  biggest.dates + " PLS picks.", "small-note"));

const recent = data.periods.filter((row) => row.period === "2023–2026");
function hitRateFor(rows, name) {
  const score = rows.find((row) => row.model === name);
  return score ? hitRate(score.hits, score.dates) : "—";
}

function resultsRow(table, label, rows, models) {
  const item = node("tr");
  const heading = node("th", label);
  heading.scope = "row";
  item.append(heading);
  for (const model of models) {
    const cell = node("td", undefined, model === selected.model ? "value" : "");
    cell.append(hitRateFor(rows, model));
    item.append(cell);
  }
  element(table).append(item);
}

for (const period of new Set(data.periods.map((row) => row.period))) {
  resultsRow("period-table", period, data.periods.filter((row) => row.period === period),
    [selected.model, data.models.full_pls, data.models.ridge, selected.benchmark]);
}

for (const phase of new Set(data.quarterly.map((row) => row.phase))) {
  resultsRow("quarterly-table", "Schedule " + phase, data.quarterly.filter((row) => row.phase === phase),
    [selected.model, data.models.full_pls, selected.benchmark]);
}

const xai = element("xai-test");
xai.append(node("p",
  "SHAP ranked features using only training data. The reduced PLS kept 12 of 23 numeric inputs plus bank identity.",
  "panel-note"));
const comparison = node("table");
for (const [label, name] of [["All 23 numeric inputs", data.models.full_pls], ["12 SHAP-selected numeric inputs", selected.model]]) {
  const line = node("tr");
  const heading = node("th", label);
  heading.scope = "row";
  const cell = node("td", undefined, "value");
  cell.append(hitRateFor(recent, name));
  line.append(heading, cell);
  comparison.append(line);
}
xai.append(comparison, node("p", "Matched 2023–2026 forecasts. LIME provides another local explanation.", "small-note"));

element("evaluation-detail").append(
  node("p", "Exact winner " + percent(selected.recent_exact_winner_rate) + " · Winner in top two " + percent(selected.recent_top_two_winner_rate), "panel-note"),
  node("p", "Return MAE " + selected.recent_mae_pp.toFixed(2) + " pp · RMSE " + selected.recent_rmse_pp.toFixed(2) + " pp", "panel-note"),
  node("p", "These 2023–2026 results come from the historical snapshot used in development.", "small-note"),
);

const replaySelect = element("replay-date");
for (const example of data.replay) {
  const option = node("option", day(example.date));
  option.value = example.date;
  replaySelect.append(option);
}

function showReplay() {
  const example = data.replay.find((item) => item.date === replaySelect.value);
  if (!example) {
    replaySelect.disabled = true;
    element("replay-results").append(node("p", "No completed forecasts are available for replay.", "subtext"));
    return;
  }
  element("replay-origin").textContent = day(example.date);
  element("replay-end").textContent = day(example.end);
  const container = element("replay-results");
  container.replaceChildren();
  for (const [label, pick] of [["Model choice", example.model], ["Benchmark choice", example.baseline]]) {
    const card = node("div", undefined, "replay-card");
    card.append(node("p", label, "meta"), node("p", pick.symbol, "overview-value"),
      node("p", "Share price return " + signed(pick.return), "subtext"),
      node("p", "Compared with peers " + signed(pick.excess), "subtext " + tone(pick.excess)),
      node("strong", pick.win ? "Beat peers" : "Did not beat peers", "outcome " + tone(pick.win ? 1 : -1)));
    container.append(card);
  }
}

replaySelect.addEventListener("change", showReplay);
showReplay();
element("script-status").hidden = true;
