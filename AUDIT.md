# Submission audit and viva evidence

**Audit scope** includes the saved CSE source tables, monthly preprocessing and model fits, outcome construction, historical evaluation, SHAP and LIME, model packaging, the executed notebook, the local and public dashboards, and the evaluator ZIP.

## Data and model

| Check | Result |
| --- | --- |
| Data keys and coverage | 38,074 source rows for five voting shares. Zero duplicate date-and-symbol keys. The 8,043 rows with missing volume do not enter the feature panel. The snapshot ends on 19 November 2026. |
| Target reconstruction | Rebuilt the peer-excess outcomes behind all 9,532 scored decisions on 2,383 dates directly from the underlying closes. Verified the three-calendar-month maturity date, last observed return endpoint, hit threshold and dated capital-action exclusions on every scored date. |
| Chronological training | Checked all 145 monthly cutoff records against the eligible label history. Every training target matured before its cutoff. Recomputed features on three truncated histories and reproduced the saved picks and scores. |
| Candidate and feature selection | The submitted eight-component PLS uses 12 numeric inputs plus bank identity. The fit for each month selects those inputs using SHAP on that month’s training data. The lecture audit found ridge's objective in the supplied slides and found no PLS in the available teaching materials. |
| Explanations and packaging | Reloaded the local trained model and matched all five forecast scores. SHAP reconstructed each score, and the numerical LIME approximation matched it within the audit tolerance. This checks explanation fidelity to the estimator. |
| Scheduled evaluation | Rebuilt the three quarterly schedules and their score counts from the calendar and picks. Forecast windows are disjoint within each schedule. The schedules themselves can overlap. |

Run `make audit` after `make repro-pls` in the evaluator bundle to repeat these checks.

## What the results support

- The selected PLS won **626/870** recent daily forecasts, against **556/870** for the 60-session laggard. On matched dates, the model was the sole winner on 186 dates and the laggard was the sole winner on 116.
- The gain varied by year. PLS led in **2023** (192/240 versus 129/240) and **2025** (160/238 versus 116/238). The laggard led in **2024** (180/240 versus 145/240) and **2026** (131/152 versus 129/152). The last scored origin was 19 August 2026, three calendar months before the snapshot ended.
- PLS picked **NTB on 513/870 recent dates** and never picked COMB in that block. A hindsight-only diagnostic that always picked NTB scored **561/870**. The label-rate rule that chose the highest historical peer-win rate using only matured training rows scored 395/870 recently and 238/369 in 2020–2022. The selected model scored 227/369 in that earlier block.
- SHAP feature selection reduced 23 numeric inputs to 12 and gained **two** recent hits over full PLS. It also added one correct quarterly pick, reduced earlier-period hits, and slightly increased return errors. A zero peer-excess forecast had lower numerical MAE and RMSE. These scores support describing the project as a bank ranking experiment with a classification-like hit metric.
- The 870 daily origins share the same three-month outcome window for many adjacent dates. The recent data allow at most 15 non-overlapping realized windows, and the archive was reused for model and feature selection. The project evaluates price returns for a fixed set of five banks. It cannot establish prospective performance, completeness before listing, or returns including dividends and trading costs.

## Dashboard and viva review

Reviewed the forecast landing panel, both explanation methods, evidence tables, replay, pending state, keyboard navigation, and narrow layouts. The dashboard has a clear prediction date and tells the reader when it is using a saved snapshot. Native bank and replay controls preserve keyboard operation. The rendering checks cover the delivered browsers and viewport sizes.

| Severity | Files and usability principle | Finding and fix |
| --- | --- | --- |
| 3 · Major | [Evidence section](templates/index.html) · Visibility of status and perceptibility | A combined recent hit rate concealed 2024 and 2026 losses and the concentration in NTB. Added annual comparisons and a pick distribution above the aggregate tables. |
| 2 · Minor | [Navigation and comparison containers](templates/index.html) and [focus handling](static/app.js) · Accessibility, structure and user control | Keyboard users had to tab past navigation and could lose orientation during page changes. Added a skip link, focus on the destination heading and named, focusable scroll regions for tables. |
| 2 · Minor | [Dashboard rendering](static/app.js) and [replay section](templates/index.html) · Error recovery and help | A browser with scripting disabled and a replay without completed dates provided little guidance. Added an explicit JavaScript message and a descriptive empty replay state. |
| 2 · Minor | [Quarterly panel](templates/index.html) and [viva plots](PLS%20Walkthrough.ipynb) · Real-world match and recognition over recall | Schedule wins and valid training dates were difficult to explain from the totals. Clarified overlapping outcomes across schedules and included an actual training timeline in the executed notebook. |

The interface uses ordinary navigation links with browser Back support, a tab order without custom controls, text labels and percentages alongside chart colors, and a consistent presenter-oriented hierarchy. The evaluator ZIP contains the full source data and the public Pages build uses the saved, curated forecast payload.

## Viva visuals

1. [Model development on matched forecasts](viva-charts/01-model-development.png) shows the move from lecture-covered ridge to full PLS and training-only XAI feature selection.
2. [Performance by year and bank concentration](viva-charts/02-performance-and-picks.png) makes the weaker years and NTB concentration visible.
3. [An actual training timeline](viva-charts/03-training-timeline.png) shows the dates to point at when explaining leakage controls.
4. [SHAP explanation for the saved top pick](viva-charts/04-shap-example.png) shows feature-level contributions in percentage points and the resulting peer-excess score.

[Executed build notebook](PLS%20Walkthrough.ipynb) · [Live evidence dashboard](https://chirana07.github.io/cse-bank-ranking/#evidence) · [Submission guide](SUBMISSION.md)
