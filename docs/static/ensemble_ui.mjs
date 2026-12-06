import { predict } from "./ensemble_model.mjs";

const model = JSON.parse(document.querySelector("#ensemble-model").textContent);
const form = document.querySelector("#scenario");
const bank = form.elements.bank;
const result = document.querySelector("#scenario-result");
const scoreContent = result.querySelector(".score-content");
const scoreDetails = result.querySelector(".score-details");
const pending = result.querySelector(".pending");
const explanation = document.querySelector("#saved-explanation");
const forecastEndpoint = window.location.hostname.endsWith(".vercel.app") ? "/api/predict" : null;
let latestRequest = 0;

const marketLabels = {
  trailing_rank_60: "Recent return rank among the five banks",
  relative_20_band: "Return vs peers over 20 trading days",
  relative_60_band: "Return vs peers over 60 trading days",
  relative_120_band: "Return vs peers over 120 trading days",
  drawdown_band: "How far the price is below its high over 60 trading days",
  volatility_band: "How much the price fluctuated over 60 trading days",
  volume_band: "Recent change in shares traded compared with peers",
  value_band: "Recent change in rupees traded compared with peers",
  sector_band: "Typical bank return over 60 trading days",
  up_fraction_band: "How often the price rose over 60 trading days",
  trend_change_band: "Change in the pace of recent returns",
};

const magnitude = (value) => Math.abs(value * 100).toFixed(2);
const formatScore = (value) => {
  const amount = magnitude(value);
  const sign = Number(amount) === 0 ? "" : value < 0 ? "−" : "+";
  return sign + amount + "%";
};

function showPending(message) {
  pending.textContent = message;
  pending.hidden = false;
  scoreContent.hidden = true;
  scoreDetails.hidden = true;
}

function showExplanation(sample) {
  let bankEffect = 0;
  const marketEffects = [];
  model.fields.forEach((field, index) => {
    const value = sample.shap[index];
    if (field.startsWith("bank_")) {
      bankEffect += value;
    } else {
      marketEffects.push({ label: marketLabels[field] ?? model.labels[field], value });
    }
  });
  marketEffects.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  const displayedEffects = [
    { label: "Bank selected · " + model.banks[sample.bank], value: bankEffect },
    ...marketEffects.slice(0, 3),
    { label: "Other market inputs combined",
      value: marketEffects.slice(3).reduce((sum, { value }) => sum + value, 0) },
  ];

  const reference = magnitude(sample.reference);
  const referenceDirection = sample.reference < 0 ? "behind peers" : "ahead of peers";
  explanation.querySelector(".reference").textContent = Number(reference) === 0
    ? "about even with peers"
    : "Rs. " + reference + " " + referenceDirection;
  explanation.querySelector(".attributions").replaceChildren(...displayedEffects.map(({ label, value }) => {
    const row = document.createElement("li");
    const amount = document.createElement("strong");
    const size = magnitude(value);
    const direction = value < 0 ? "Down" : "Up";
    amount.textContent = Number(size) === 0 ? "No change" : direction + " Rs. " + size;
    row.append(label, amount);
    return row;
  }));
}

async function calculate() {
  const request = ++latestRequest;
  try {
    const sample = model.snapshots.find((item) => item.bank === bank.value);
    let value;
    if (forecastEndpoint) {
      showPending("Calculating the prediction…");
      const response = await fetch(forecastEndpoint + "?" + new URLSearchParams({ bank: sample.bank }));
      if (!response.ok) throw new Error("The forecast service is temporarily unavailable. Select Predict to try again.");
      value = await response.json();
      if (request !== latestRequest) return;
      if (value.bank !== sample.bank || value.snapshot !== model.snapshot) {
        throw new Error("The dashboard and prediction service are on different versions. Reload this page to retry.");
      }
    } else {
      value = predict(model, sample.bank, sample.inputs);
    }
    const name = model.banks[sample.bank];
    const direction = value.score < 0 ? "behind" : "ahead of";
    const amount = magnitude(value.score);
    const meaning = Number(amount) === 0
      ? `${name} is predicted to finish about even with the other four banks’ average, starting from Rs. 100 each.`
      : `${name} is predicted to finish Rs. ${amount} ${direction} the other four banks’ average, starting from Rs. 100 each.`;

    result.querySelector(".score").textContent = formatScore(value.score);
    result.querySelector(".score-meaning").textContent = meaning;
    const treeWeight = Math.round(100 * model.catboost_weight);
    result.querySelector(".components").textContent =
      "PLS predicts " + formatScore(value.linear) + " (" + (100 - treeWeight) + "% weight). " +
      "CatBoost predicts " + formatScore(value.tree) + " (" + treeWeight + "% weight).";
    showExplanation(sample);
    pending.hidden = true;
    scoreContent.hidden = false;
    scoreDetails.hidden = false;
  } catch (error) {
    if (request === latestRequest) showPending(error.message);
  }
}

async function setupReplay() {
  const panel = document.querySelector("#historical-replay");
  const controls = panel.querySelector("form");
  const dateField = controls.elements.date;
  const status = panel.querySelector(".replay-status");
  const result = panel.querySelector(".replay-result");
  const dateFormat = new Intl.DateTimeFormat("en-GB", {dateStyle: "medium", timeZone: "UTC"});
  const describeGap = (value, observed = false) => {
    const direction = value < 0 ? " behind" : " ahead";
    if (Number(magnitude(value)) === 0) return observed ? "Within Rs. 1.25 of peers" : "About even";
    if (observed && Math.abs(value) === .4) return "At least Rs. 38.75" + direction;
    return (observed ? "About Rs. " : "Rs. ") + magnitude(value) + direction;
  };
  try {
    const response = await fetch(panel.dataset.source);
    if (!response.ok) throw new Error("Replay data unavailable");
    const rows = await response.json();
    const byDate = new Map(rows.map((row) => [row.date, row]));
    dateField.min = rows[0].date;
    dateField.max = rows.at(-1).date;
    const hit = rows.findLast((row) => row.model.hit);
    const miss = rows.findLast((row) => !row.model.hit);
    const examples = [...panel.querySelectorAll("[data-example]")];

    function show(day) {
      dateField.value = day;
      const row = byDate.get(day);
      for (const button of examples) {
        button.setAttribute("aria-pressed", String(button.value === day));
      }
      result.hidden = !row;
      status.classList.toggle("is-summary", Boolean(row));
      if (!row) {
        dateField.setAttribute("aria-invalid", "true");
        dateField.setAttribute("aria-describedby", status.id);
        status.textContent = "No scored forecast on this date. Try another date or one of the examples.";
        return;
      }
      dateField.removeAttribute("aria-invalid");
      dateField.removeAttribute("aria-describedby");
      for (const [selector, date] of [[".replay-origin", row.date], [".replay-end", row.end]]) {
        const time = result.querySelector(selector);
        time.dateTime = date;
        time.textContent = dateFormat.format(new Date(date));
      }
      for (const method of ["model", "rule"]) {
        const card = result.querySelector('[data-method="' + method + '"]');
        const pick = row[method];
        card.querySelector(".pick-name").textContent = model.banks[pick.bank] + " (" + pick.bank + ")";
        const outcome = card.querySelector(".outcome");
        outcome.textContent = pick.hit ? "Beat peers" : "Did not beat peers";
        outcome.dataset.hit = String(pick.hit);
        card.querySelector(".replay-actual").textContent = describeGap(pick.gap, true);
      }
      result.querySelector(".replay-score").textContent = describeGap(row.model.score);
      status.textContent = dateFormat.format(new Date(day)) + ". The model picked " +
        model.banks[row.model.bank] + (row.model.hit ? ", which beat its peers." : ", which did not beat its peers.");
    }

    controls.addEventListener("submit", (event) => {
      event.preventDefault();
      show(dateField.value);
    });
    for (const button of examples) {
      const sample = button.dataset.example === "hit" ? hit : miss;
      if (sample) {
        button.value = sample.date;
        button.addEventListener("click", () => show(sample.date));
        button.disabled = false;
      }
    }
    dateField.disabled = false;
    controls.querySelector('[type="submit"]').disabled = false;
    show((hit ?? rows.at(-1)).date);
  } catch {
    status.textContent = "Historical forecasts are temporarily unavailable. Reload the page to try again.";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  await calculate();
  result.scrollIntoView({ block: "nearest" });
});
bank.addEventListener("change", calculate);
calculate();
setupReplay();
