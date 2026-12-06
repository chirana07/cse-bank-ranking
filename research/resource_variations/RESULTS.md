# Three-month CSE bank ranking experiments

## Assignment candidate after checking the lectures

The regression lecture teaches ridge's squared-error objective with a squared-coefficient penalty on page 85. Ridge therefore serves as a benchmark for the assignment's requirement to learn a model outside the lectures. Partial Least Squares (PLS) regression was absent from the available lecture and lab materials I checked. The search covers the materials available here and cannot confirm coverage in an unrecorded class.

On the same three-month CSE target and forecast dates, the replacement study compared 13 PLS, spline-additive and Gaussian-process variants. PLS with eight supervised components was the strongest practical replacement. It forms weighted combinations of input features using historical peer returns during training. That lets it rank the five banks using the same price-and-volume panel. [How PLS fits its components](https://scikit-learn.org/1.4/modules/cross_decomposition.html)

| Model | 2012–2018 | 2020–2022 | 2023–2026 | Quarterly checks |
| --- | ---: | ---: | ---: | --- |
| 60-session laggard | 51.18% | 41.28% | 65.92% | 11/20, 8/22, 13/21 |
| Tuned ridge benchmark | 55.61% | 58.62% | 72.14% | 14/20, 13/22, 16/21 |
| PLS with eight components | 54.38% | 61.75% | 72.91% | 14/20, 14/22, 15/21 |
| PLS with eight components and 12 SHAP-selected numeric inputs | 54.05% | 62.76% | 73.13% | 14/20, 14/22, 16/21 |

For the SHAP experiment, each monthly training fold computed mean absolute SHAP contributions of the original 23 numeric features and refit PLS with the top 12, 16 or 20, keeping bank identity in all three versions. The attribution reference and feature rankings use only matured training data. The 12-input variant got 626 of 870 recent picks right. The full PLS got 624, the tuned ridge got 620 and the laggard got 556. Compared with full PLS, SHAP pruning added four hits in 2020–2022, added two hits in 2023–2026 and lost four in 2012–2018. In the recent block, MAE increased from 6.77 to 6.84 percentage points and RMSE increased from 9.01 to 9.11. This is a modest gain on the project's primary ranking metric and removes 11 numeric inputs. The exact-winner gap and error metrics show why the claim is limited to that metric. The laggard still got 131 of 152 picks right in 2026 alone versus 129 for both PLS versions.

The number of components and feature budget were selected using results from this archive. Treat both as historical candidates pending a new market period. The study lives in the research directory. The app and DVC submission pipeline still use the existing project model.

Run `uv run --frozen python -m research.resource_variations.replacements` and `uv run --frozen python -m research.resource_variations.pls_shap` from the project root. The scripts check that each fit ends before the forecast cutoff and that the same 2,383 dates are scored. The SHAP script reproduces the full PLS results before comparing the reduced variants and verifies that contributions reconstruct the scores.

[Replacement results](replacement_blocks.csv) · [Replacement quarterly scores](replacement_schedules.csv) · [Regression and ranking metrics](replacement_metrics.csv) · [SHAP variant results](pls_shap_blocks.csv) · [SHAP quarterly scores](pls_shap_schedules.csv) · [SHAP ranking and regression metrics](pls_shap_metrics.csv) · [Inputs selected per training fold](pls_shap_inputs.csv) · [Example SHAP scores](pls_shap_example.csv)

## LIME-guided PLS experiments

**Keep the eight-component PLS with 12 SHAP-selected numeric inputs and bank identity.** None of the 31 new configurations cleared the replacement criterion. Continuous LIME with 12 inputs gained one recent daily hit and lost one quarterly hit and five middle-period daily hits. Combining the rankings matched SHAP in all three quarterly schedules and in the recent block.

| Feature selection | 2012–2018 | 2020–2022 | 2023–2026 | Quarterly checks |
| --- | ---: | ---: | ---: | --- |
| SHAP, 12 numeric inputs | 573/1,144 | 227/369 | 626/870 | 14/20, 14/22, 16/21 |
| Continuous LIME, 12 numeric inputs | 578/1,144 | 222/369 | 627/870 | 14/20, 14/22, 15/21 |
| Observed-neighbor LIME, 12 numeric inputs | 577/1,144 | 225/369 | 624/870 | 14/20, 14/22, 15/21 |
| Combined SHAP and LIME, 12 numeric inputs | 576/1,144 | 225/369 | 626/870 | 14/20, 14/22, 16/21 |

The table counts hits across dates. The selection checks also use hit rates that weight years equally. Continuous LIME scored 73.23% in the recent block on that measure versus 73.13% for SHAP. Shortening or extending the training fit to three or eight years reduced recent performance in the tested configurations. Clipping extreme training labels reduced it too. Six or ten PLS components recovered a few earlier hits with SHAP and lost ground recently. The archive has been reused for model selection, so this table does not establish future superiority.

LIME fits a small weighted linear model around an individual PLS prediction. For each monthly cutoff, use three evenly spaced dates and all five banks from the mature training history as examples. Hold the bank identity fixed while explaining the numerical inputs. Rank the features by their mean absolute local weights, refit PLS on the selected columns and score the same 2,383 forecast dates. The local fit's R² measures agreement with PLS scores near the example. Backtest hit rates measure agreement with observed outcomes. [Original LIME paper](https://arxiv.org/abs/1602.04938)

The comparison used continuous perturbations, quartile perturbations, a repeat with a different seed and mixed ranks. Follow-up diagnostics used nearby observed records from the same bank and a consensus of SHAP and continuous LIME. The grid varied feature budgets, PLS components, training windows and clipping of unusually large training targets. The three- and eight-year fits reused the feature ranking estimated from the reference training window. All feature rankings, model preprocessing and target clipping used only information before the forecast cutoff.

The replacement criterion required a gain in at least two historical blocks, at least the same recent equal-year hit rate, and at least one extra quarterly hit in a schedule. At least two quarterly schedules had to match or improve and no schedule could lose more than one hit. These are practical comparison criteria on a reused archive. Quarterly schedules use different starting months and can overlap with each other.

Continuous and observed-neighbor LIME had mean local fit R² near 1.00. Quartile LIME averaged 0.35 after simplifying inputs into bins. A continuous LIME explanation is available for the chosen SHAP-trained PLS on the 19 August 2026 forecast, including each bank's local fit and contribution weights. Here it is a second explanation of an individual ranking, while SHAP remains the feature-selection method.

Reproduce the study with `uv run --frozen --with lime==0.2.0.1 python -m research.resource_variations.pls_lime` from the project root. The LIME dependency is added to the research run only.

[Historical blocks](pls_lime_blocks.csv) · [Quarterly schedules](pls_lime_schedules.csv) · [Ranking and regression metrics](pls_lime_metrics.csv) · [Selection checks](pls_lime_selection.csv) · [Inputs and local fidelity](pls_lime_inputs.csv) · [Example local explanations](pls_lime_example.csv)

## Earlier ridge study

**Best practical candidate from this archive** is the original richer price-and-volume ridge with its penalty reduced from 100 to 10. It improved the equal-year hit rate in all three historical blocks and won more often on two of the three quarterly schedules, tying the third. Penalty 25 produced the same quarterly results. The extra quant features helped in some periods. Their best variants had weaker quarterly consistency or required skipping many dates. This is a research result. The current app and earlier assignment files were left in place.

A forecast starts with the latest closes of the five banks. The model estimates each bank's return over the next three calendar months minus the mean return of the other four. It ranks those five estimates and picks the highest. A **hit** means the chosen bank beat the other four's average price return. A hit can occur when the chosen bank's own price falls. The 60-session laggard simply picks whichever bank had the lowest trailing 60-session price return.

## Full-coverage results

The table averages the hit rates of the calendar years within each block, so a year with more eligible trading dates cannot dominate a block. Denominators below are the total eligible forecast origins. Nearby daily forecasts share much of the same three-month outcome window.

| Model or rule | 2012–2018 (1,144) | 2020–2022 (369) | 2023–2026 (870) |
| --- | ---: | ---: | ---: |
| 5-session laggard | 52.18% | 55.51% | 53.67% |
| 60-session laggard | 51.18% | 41.28% | 65.92% |
| Existing richer ridge, penalty 100 | 55.10% | 58.54% | 70.68% |
| Ridge plus 60-session OLS spreads | 55.11% | 57.63% | 70.84% |
| Ridge plus rolling PCA | 55.59% | 61.96% | 70.03% |
| Ridge plus Kalman | 56.84% | 54.28% | 71.30% |
| Ridge plus AR(1) | 54.43% | 64.87% | 69.62% |
| Ridge plus EWMA and GARCH-like volatility | 53.75% | 56.80% | 70.19% |
| Full quant feature set, penalty 100 | 55.89% | 60.19% | 70.66% |
| **Full quant feature set, penalty 25** | **59.73%** | **63.21%** | **71.49%** |
| **Existing richer features, penalty 10** | **55.61%** | **58.62%** | **72.14%** |
| Existing richer features, penalty 25 | 55.52% | 59.01% | 71.93% |
| Quant set, penalty 25, without Kalman | 59.37% | 65.43% | 72.58% |
| Quant set, penalty 25, without OLS spreads | 61.38% | 66.21% | 71.86% |

The first pass compared 25 new variants and three references. It included both spread methods at 60, 120, and 240 sessions, standalone reversal rules, ridge variants, elastic net, a shallow tree, different training windows, and a volatility-adjusted ranking. The full quant ridge at penalty 25 led the original candidates by the early block and by recent equal-year hit rate. It added five recent hits over the incumbent, with 50 gained and 45 lost on the same dates. Its recent mean peer excess was 3.85 percentage points versus the incumbent's 4.01.

In 17 diagnostic fits, reducing the penalty with the existing features alone produced 14 more recent hits than the incumbent, with 19 gained and five lost. The penalty shrinks the model's learned coefficients. Reducing it allows the same inputs to move the predicted scores more. The penalty-10 ridge's recent mean peer excess was 4.29 percentage points. Within 2026 alone the 60-session laggard got 131 of 152 dates right, and this ridge got 123.

## Quarterly schedules

These were preset in the earlier study. Each schedule uses dates spaced at least three months apart, so its own outcome windows do not overlap. The three schedules are alternative starting-month offsets and can overlap with one another. They cover 2020 onward. Report them individually.

| Model or rule | Schedule 1 | Schedule 2 | Schedule 3 |
| --- | ---: | ---: | ---: |
| 60-session laggard | 11/20 | 8/22 | 13/21 |
| Existing richer ridge, penalty 100 | 13/20 | 13/22 | 14/21 |
| Full quant set, penalty 25 | 13/20 | 12/22 | 14/21 |
| **Existing features, penalty 10 or 25** | **14/20** | **13/22** | **16/21** |
| Quant set without Kalman, penalty 25 | 14/20 | 12/22 | 16/21 |
| Quant set without OLS spreads, penalty 25 | 13/20 | 12/22 | 15/21 |

The original pass had zero candidates that improved every daily block and at least two quarterly schedules. The simpler lower-penalty diagnostic meets those numerical criteria on the reused archive. The choice of penalty 10 over 25 uses the recent block as a tiebreaker. The two values provide a local sensitivity check. The gain over the incumbent on the quarterly schedules is one hit, zero hits, and two hits, respectively. This makes penalty 10 the practical candidate for the next evaluation. Both the diagnostic selection and the headline recent confidence result need fresh periods for confirmation.

## Evaluation of the tuned ridge scores

The model was refit at each monthly cutoff using targets that had already matured. The follow-up saved metrics for all five banks on each of the same 2,383 forecast dates, covering 11,915 out-of-sample bank-date scores per model. The table pools all dates within each period. The main backtest above gives each year equal weight.

| Metric for 2023–2026 | Ridge, penalty 10 | Ridge, penalty 100 | 60-session laggard | Predict zero peer excess |
| --- | ---: | ---: | ---: | ---: |
| Pick beat peer average | 620/870 | 606/870 | 556/870 | — |
| Pick was the best-performing bank | 38.51% | 38.05% | 30.57% | — |
| Best-performing bank appeared in top two | 55.29% | 55.06% | 45.63% | — |
| Mean Spearman rank correlation | 0.211 | 0.201 | 0.186 | — |
| Actual peer excess of chosen bank | 4.46 pp | 4.16 pp | 2.33 pp | — |
| Average gap to the actual best bank | 5.62 pp | 5.92 pp | 7.75 pp | — |
| MAE for estimated peer excess | 6.82 pp | 6.54 pp | — | 6.19 pp |
| RMSE for estimated peer excess | 9.11 pp | 8.81 pp | — | 8.49 pp |

The tuned ridge gained recent ranking hits while increasing the absolute error of the predicted return values. The zero forecast had lower MAE and RMSE than either ridge in every block. Treat the ridge output as a ranking score in the demo. In 2012–2018, pooling dates gave the tuned ridge 592 wins and the laggard 596. The tuned ridge's lead on the equal-year measure reflects different weights across years. The laggard sorts banks by past returns, so MAE and RMSE for future peer-excess forecasts apply only to the ridge models and the zero forecast. [All period metrics](evaluation_blocks.csv) · [Per-bank metrics](evaluation_banks.csv)

## Confidence filters

The score gap is the difference between the best and second-best predicted peer excess. A two-year median filter keeps a forecast only when the gap reaches the median of earlier gaps in its lookback. A four-year 25th-percentile filter is looser. The study evaluated 40 initial policies and 36 follow-up score-gap variants. All scored the laggard on the exact dates retained by each filter.

| Variant and filter | Period | Model hits | Laggard hits on same dates | Skipped scorable dates |
| --- | --- | ---: | ---: | ---: |
| Existing richer ridge, two-year median | 2023–2026 | 352/433 | 306/433 | 437/870 |
| Full quant ridge, penalty 25, two-year median | 2012–2018 | 185/353 | 176/353 | 791/1,144 |
| Full quant ridge, penalty 25, two-year median | 2020–2022 | 152/241 | 99/241 | 128/369 |
| Full quant ridge, penalty 25, two-year median | 2023–2026 | 296/367 | 259/367 | 503/870 |
| Core ridge, penalty 10, four-year 25th percentile | 2012–2018 | 182/446 | 215/446 | 698/1,144 |
| Core ridge, penalty 10, four-year 25th percentile | 2020–2022 | 187/314 | 137/314 | 55/369 |
| Core ridge, penalty 10, four-year 25th percentile | 2023–2026 | 472/618 | 423/618 | 252/870 |
| Quant set without Kalman, four-year median | 2023–2026 | 275/337 | 244/337 | 533/870 |

The full quant ridge's median threshold was selected using the early block with a minimum 30% coverage. It beat the laggard on retained dates in all three blocks and quarterly schedules, with **10/11 vs 7/11**, **6/12 vs 4/12**, and **8/10 vs 6/10**. The schedules had 20, 22 and 21 scoreable dates, so it skipped 9, 10, and 11. Across all recent dates, using the laggard whenever this model skipped would have got 593/870, compared with 611/870 for the unfiltered joint model and 620/870 for the unfiltered core ridge.

The highest recent equal-year hit rate with at least 30% recent coverage was **81.88%** from the quant set without Kalman and its four-year median filter. It skipped 61% of the recent dates and 84% of the early dates. On retained early dates it got 98/184 overall versus the laggard's 108/184. This threshold was identified after examining recent results, so the early-selected full-quant two-year median is the more defensible selective comparison.

A learned logistic probability filter took the score, gap, and agreement with the laggard and fitted on already-matured forecasts. For the full quant ridge, its Brier error improved on the past win-rate baseline only in the recent block (0.209 vs 0.215, lower is better). It degraded in the first two blocks. The score gap remains a ranking signal. These comparisons provide limited support for interpreting it as a probability.

## What the references added

PCA measures how a bank's returns differ from a shared sector-wide movement. Removing PCA from the joint penalty-25 model reduced its recent equal-year hit rate from 71.49% to 67.99%. Removing OLS spreads raised the rates in the early and middle blocks, and gave similar recent performance. Standalone ratio reversal looked useful recently (70.80%) and was weaker in the middle block (44.95%). Kalman and AR showed gains in different blocks. Volatility helped describe risk and produced mixed prediction results. The biggest practical improvement for a pick on every date came from tuning ridge on the original features.

A grouped SHAP check on the joint model's forecast at the 19 November 2026 close reconstructs each bank's score. For NTB, bank identity contributed about +7.56 percentage points and the existing price-and-volume inputs contributed about −1.72 points. The final estimated peer excess was +5.79 points after all terms. Those figures describe model behavior on that date. The example does not establish a realized win or a validated SHAP-guided feature change for the simpler ridge. [Grouped SHAP scores](shap_example.csv)

The screenshots about derivatives, stake size, portfolio weights, and order books cover different outputs and data needs. [Resource review and primary sources](RESOURCES.md)

## Reproduction

From the CSE Bank Ranking project root, run:

```sh
uv run --frozen python -m research.resource_variations.compare
uv run --frozen python -m research.resource_variations.confidence
uv run --frozen python -m research.resource_variations.ablation
uv run --frozen python -m research.resource_variations.evaluate_ridge
uv run --frozen python -m research.resource_variations.verify
```

Every model fits on monthly cutoffs, with scaling, imputation and encoding fitted inside the training pipeline. Target windows finish before each training cutoff, and the new features only use observations available by the forecast close. The checks reproduce labels on all 66,724 original scored picks, recompute new features on three truncated histories, rederive gap cutoffs, verify schedule non-overlap within each offset, and check that the SHAP contributions sum to the forecasts. The project tests passed and DVC reports its data and stages are current.

[Protocol](PROTOCOL.md) · [All ranking variants](ranking_blocks.csv) · [Year-by-year results](ranking_years.csv) · [Quarterly results](ranking_schedules.csv) · [Diagnostic fits](ablation_blocks.csv) · [Diagnostic schedules](ablation_schedules.csv) · [Confidence policies](filter_blocks.csv) · [Confidence schedules](filter_schedules.csv) · [Follow-up filters](ablation_filter_blocks.csv) · [Follow-up filter schedules](ablation_filter_schedules.csv) · [Probability checks](probability_check.csv)
