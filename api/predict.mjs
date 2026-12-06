import { readFileSync } from "node:fs";
import { join } from "node:path";

import { predict } from "../docs/static/ensemble_model.mjs";

const page = readFileSync(join(process.cwd(), "docs", "index.html"), "utf8");
const payload = page.match(/id="ensemble-model">([^<]+)<\/script>/);
const model = JSON.parse(payload[1]);

export default {
  fetch(request) {
    if (request.method !== "GET") {
      return Response.json({ error: "Use GET to request a prediction." }, {
        status: 405, headers: { Allow: "GET" },
      });
    }
    const bank = new URL(request.url).searchParams.get("bank");
    const sample = model.snapshots.find((item) => item.bank === bank);
    if (!sample) {
      return Response.json({
        error: "Select a bank by its code.",
        banks: Object.keys(model.banks),
      }, { status: 400 });
    }
    const prediction = predict(model, bank, sample.inputs);
    console.info(JSON.stringify({
      event: "prediction_served",
      bank,
      snapshot: model.snapshot,
    }));
    return Response.json({
      bank,
      snapshot: model.snapshot,
      ...prediction,
    });
  },
};
