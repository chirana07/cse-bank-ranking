import { predict } from "./ensemble_model.mjs";

const model = JSON.parse(document.querySelector("#ensemble-model").textContent);
const form = document.querySelector("#scenario");
const bank = form.elements.bank;
const restore = document.querySelector("#restore-preset");
const result = document.querySelector("#scenario-result");
const scoreContent = result.querySelector(".score-content");
const scoreDetails = result.querySelector(".score-details");
const pending = result.querySelector(".pending");
const explanation = document.querySelector("#saved-explanation");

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
  const features = model.fields.map((field, i) => ({
    label: model.labels[field] ?? "Bank identity · " + field.slice(5),
    value: sample.shap[i],
  })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));

  explanation.querySelector(".reference").textContent = formatScore(sample.reference);
  explanation.querySelector(".attributions").replaceChildren(...features.slice(0, 5).map(({ label, value }) => {
    const row = document.createElement("li");
    const amount = document.createElement("strong");
    amount.textContent = formatScore(value);
    row.append(label, amount);
    return row;
  }));
}

function loadPreset() {
  const sample = model.snapshots.find((item) => item.bank === bank.value);
  for (const [field, value] of Object.entries(sample.inputs)) form.elements[field].value = value;
  calculate();
}

function calculate() {
  const sample = model.snapshots.find((item) => item.bank === bank.value);
  const fields = Object.fromEntries(Object.keys(sample.inputs).map(
    (field) => [field, Number(form.elements[field].value)],
  ));
  try {
    const value = predict(model, bank.value, fields);
    const isSaved = Object.entries(sample.inputs).every(([field, band]) => fields[field] === band);
    const direction = value.score < 0 ? "below" : "above";
    const amount = magnitude(value.score);
    const meaning = Number(amount) === 0
      ? "Starting at Rs. 100 each, this bank is expected to finish about even with the four-bank average."
      : "Starting at Rs. 100 each, this bank is expected to finish Rs. " + amount + " " + direction + " the four-bank average.";

    result.querySelector(".score").textContent = formatScore(value.score);
    result.querySelector(".score-context").textContent = model.banks[bank.value] + (isSaved ? " · saved inputs" : " · edited inputs");
    result.querySelector(".score-meaning").textContent = meaning;
    const treeWeight = Math.round(100 * model.catboost_weight);
    result.querySelector(".components").textContent =
      (100 - treeWeight) + "% PLS (" + formatScore(value.linear) + ") + " +
      treeWeight + "% CatBoost (" + formatScore(value.tree) + ")";
    restore.hidden = isSaved;
    if (isSaved) showExplanation(sample);
    explanation.hidden = !isSaved;
    result.querySelector(".edited-explanation").hidden = isSaved;
    pending.hidden = true;
    scoreContent.hidden = false;
    scoreDetails.hidden = false;
  } catch (error) {
    showPending(error.message);
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  calculate();
  result.scrollIntoView({ block: "nearest" });
});
form.addEventListener("change", (event) => {
  if (event.target === bank) {
    loadPreset();
  } else {
    restore.hidden = false;
    showPending("Inputs changed. Select Predict to see the updated estimate.");
  }
});
restore.addEventListener("click", () => {
  loadPreset();
  form.querySelector('button[type="submit"]').focus();
});
loadPreset();
