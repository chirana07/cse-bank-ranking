import { predict } from "./ensemble_model.mjs";

const model = JSON.parse(document.querySelector("#ensemble-model").textContent);
const form = document.querySelector("#scenario");
const bank = form.elements.bank;
const result = document.querySelector("#scenario-result");
const explanation = document.querySelector("#saved-explanation");
const percent = (number) => (number >= 0 ? "+" : "−") + Math.abs(number * 100).toFixed(2) + " pp";
const choose = (symbol) => model.snapshots.find((item) => item.bank === symbol);

function loadPreset() {
  const sample = choose(bank.value);
  for (const [field, value] of Object.entries(sample.inputs)) form.elements[field].value = value;
  const features = model.fields.map((field, i) => ({
    label: model.labels[field] ?? "Bank identity · " + field.slice(5),
    value: sample.shap[i],
  })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  explanation.querySelector("h3").textContent = "Saved " + bank.value + " explanation";
  explanation.querySelector(".reference").textContent = percent(sample.reference);
  explanation.querySelector(".attributions").replaceChildren(...features.slice(0, 5).map(({label, value}) => {
    const row = document.createElement("li");
    const amount = document.createElement("strong");
    amount.textContent = percent(value);
    row.append(label, amount);
    return row;
  }));
  calculate();
}

function calculate() {
  const fields = Object.fromEntries(model.fields.filter((field) => !field.startsWith("bank_")).map(
    (field) => [field, Number(form.elements[field].value)],
  ));
  try {
    const value = predict(model, bank.value, fields);
    const isSaved = Object.entries(choose(bank.value).inputs).every(([field, band]) => fields[field] === band);
    result.querySelector(".score").textContent = percent(value.score);
    result.querySelector(".score-context").textContent = bank.value + (isSaved ? " · saved inputs" : " · edited scenario");
    result.querySelector(".components").textContent = "CatBoost " + percent(value.tree) + " · PLS " + percent(value.linear);
    result.querySelector(".pending").textContent = "";
    explanation.hidden = !isSaved;
  } catch (error) {
    result.querySelector(".pending").textContent = error.message;
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  calculate();
});
form.addEventListener("change", (event) => {
  if (event.target === bank) {
    loadPreset();
  } else {
    result.querySelector(".pending").textContent = "Inputs edited. Select Predict to update the score.";
    explanation.hidden = true;
  }
});
document.querySelector("#restore-preset").addEventListener("click", loadPreset);
loadPreset();
