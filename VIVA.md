# CSE Bank Ranking presentation guide

Aim for 4 minutes 40 seconds, including the public demo.

| Time | What to explain |
| --- | --- |
| 0:00–0:35 | Introduce the five CSE banks and the three-calendar-month peer comparison. |
| 0:35–1:15 | Show the published dataset, the dates, feature bands and one price-return example. |
| 1:15–2:05 | Explain why the fits follow the calendar. Show how PLS and CatBoost contribute to one score. |
| 2:05–3:15 | Compare the methods on identical dates. Explain recent hit rate, the overlapping windows and the quarterly check. |
| 3:15–4:40 | Choose a bank and select **Predict**. Show **Two ways to pick a bank** and explain why the model picks Nations Trust Bank while the rule picks Seylan Bank. Open **How the model got this score** to show SHAP. |

If you demonstrate the what-if example from the slides, choose Commercial Bank and open **Edit the saved inputs**. Change **Past performance against the other banks** from **Second strongest** to **Strongest of the five**, then select **Predict**. The score changes from −1.87% to −2.11% of starting value.

## Explain the output once

If a bank returns 8% over three months and its four peers average 5%, its excess return is +3 percentage points. The model estimates a comparable number before the three months have passed. Ranking five scores and applying the same rule to each historical date gives the peer-hit result.

## Explain the two learners

PLS finds combinations of correlated inputs that help predict the target. CatBoost adds shallow trees sequentially to reduce prediction error. If PLS estimates +2 pp and CatBoost estimates +4 pp, the selected 85%/15% blend gives +2.3 pp. The weight came from comparing configurations on sampled pre-2023 dates.

## Explain the comparison

The 60-session laggard always picks the weakest recent bank. It got 556 of 870 recent decisions right, while the ensemble and PLS each got 534. The ensemble reduced MAE from 6.50 pp for PLS to 6.37 pp. Standalone CatBoost reached 6.13 pp but produced fewer recent peer hits. Daily outcomes overlap. Three separately phased quarterly comparisons reduce overlap within a schedule and contain about 20 dates each.

## Explain SHAP and reproducibility

SHAP attributes the score to model inputs relative to a reference. Removing the two lowest-attribution bands reduced recent hits from 534 to 526. The full model stayed in the app. DVC re-runs chronological training from the exact public CSV. MLflow records the configuration, dataset hash and results. GitHub Pages serves the JavaScript model and editable form.

[Open the public demo](https://chirana07.github.io/cse-bank-ranking/) · [Training dataset](https://github.com/chirana07/cse-bank-ranking/tree/main/data/published) · [Results](RESULTS.md)
