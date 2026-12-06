# Three-month forecasting results

Each model assigns a peer-excess score to every available bank on a decision date. The highest-scored bank is the pick. A peer hit means its realized price return exceeded the mean price return of its four peers. The 60-session laggard picks the bank with the weakest recent return and has no numerical return forecast.

For example, suppose the selected bank gains 4% over the next three months. If its four peers average 1%, it is a peer hit with +3 percentage points of excess return. Another bank can still finish first. MAE asks how far the numeric scores are from the realized return bands across all five banks on every evaluated date. A method can lower MAE and leave the order of the five scores unchanged.

## Model selection

The final training data contains 14,775 labelled rows for five CSE-listed banks. The model uses a 60-session trailing-return rank, ten ordinal feature bands and one-hot bank identity. PLS projects correlated inputs onto six supervised components. CatBoost uses shallow boosted trees to capture interactions and thresholds. Both predict the representative value of the published peer-excess band.

Monthly walk-forward fits use training labels whose windows matured before the fit date. The fit uses up to five years of recent training rows and can expand earlier if fewer than 60 dates are available in those five years. At least 100 training dates are needed for the backtest to produce a score. A 12-way grid combined three tree configurations with four weights. It ranked the mean peer hit rate across the two pre-2023 periods on every ninth scored date, with MAE as the first tiebreaker. The selected combination used 45 depth-2 trees, learning rate 0.06, L2 leaf penalty 10 and a 15% tree weight. The retained specification was run across all matched dates. The project also used the 2023–2026 period for exploratory analysis, so treat the comparison as chronological historical evidence. [Tuning table](reports/ensemble/tuning.csv)

## Matched daily forecasts

| Method | 2012–2018 | 2020–2022 | 2023–2026 | Recent MAE | Recent RMSE | Recent sign F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost–PLS | 543/1,144 | 195/369 | 534/870 | 6.37 pp | 8.70 pp | 0.534 |
| CatBoost | 544/1,144 | 209/369 | 494/870 | 6.13 pp | 8.47 pp | 0.525 |
| PLS | 543/1,144 | 188/369 | 534/870 | 6.50 pp | 8.81 pp | 0.535 |
| 60-session laggard | 596/1,144 | 164/369 | 556/870 | — | — | — |

The 2023–2026 hit rates were 61.4% for the ensemble and 63.9% for the laggard. The ensemble’s exact-winner rate was 32.1%, compared with 32.0% for PLS and 30.6% for the laggard. The ensemble’s recent bank-row confusion matrix was TN 1,184, FP 1,009, FN 1,005 and TP 1,152. Numerical errors use the representative value of the released return band. The fields in the full metrics table include top-two accuracy and the confusion matrices. [Period results](reports/ensemble/periods.csv) · [Metrics](reports/ensemble/metrics.csv) · [Yearly hit counts](reports/ensemble/years.csv)

## Quarterly schedules and SHAP experiment

Daily forecast windows overlap. Three 2020–2026 quarterly schedules space decision origins by at least three calendar months within each schedule. The ensemble and PLS recorded 14/20, 11/22 and 14/21 hits. The laggard recorded 11/20, 8/22 and 13/21 and CatBoost recorded 9/20, 12/22 and 15/21. The schedules use different starting dates and can overlap with one another. They support a sensitivity check with small samples. [Quarterly scores](reports/ensemble/quarterly.csv)

TreeSHAP explains the CatBoost component. The PLS component uses an independent linear SHAP decomposition around the training feature mean. The displayed ensemble attributions and reference score are the weighted sums of these components. The saved contributions sum to the model output. Correlated features can share or redistribute attribution.

An exploratory removal experiment ranked the ordinal features by mean absolute SHAP on pre-2023 forecasts. Removing the two least influential bands, 20-session relative return and relative traded value, produced 526/870 recent hits versus 534/870 with all bands. This experiment retained all bands for deployment. [Importance](reports/ensemble/shap_importance.csv) · [Ablation results](reports/ensemble/shap_ablation.csv)

## Limitations and future work

Outcome screening excludes cases with missing or unreliable future prices, so retrospective results reflect scoreable dates. The universe is fixed to five banks. Most adjacent daily forecasts share part of the same outcome window. The study excludes cash dividends, transaction costs and execution constraints. A prospective test should commit forecast dates before observing outcomes, then measure coverage, availability and total returns with verified actions.
