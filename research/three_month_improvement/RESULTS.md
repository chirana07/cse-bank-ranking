# Improving the three-month CSE forecast

**More informative price and volume features gave the best added result.** The new ridge scored 70.7%, versus 69.3% for the existing rolling five-year ridge, on the same 870 dates in 2023–2026. The gain was modest, and both models scored the same number of wins in each of the three later non-overlapping schedules. The test files live separately from the app.

## Same dates and target

The model selects one of the same five voting shares at the origin close. A win means that share's three-calendar-month price return beats the average price return of the other four. All methods use the same 2,383 scored origins. Each monthly model fit uses only prior training outcomes whose full calendar target date already passed. The matched risk screens are unchanged. Rates in the table give every scored year equal weight.

| Variant | 2012–2018 | 2020–2022 | 2023–2026 |
| --- | ---: | ---: | ---: |
| 60-session laggard | 51.2% | 41.3% | 65.9% |
| Existing five-year ridge with bank identity | 54.4% | 56.1% | 69.3% |
| More shrinkage on bank identity | 55.9% | 47.9% | 66.5% |
| 18-month recency weighting | 51.2% | 57.8% | 64.6% |
| Training balanced by origin quarter | 54.4% | 48.2% | 67.7% |
| Five-year direct logistic | 45.0% | 70.3% | 56.7% |
| Five-year ridge with sector context | 48.6% | 55.2% | 67.7% |
| Equal ridge and laggard ranks | 55.7% | 47.6% | 63.8% |
| Learned switch between ridge and laggard | 53.0% | 56.1% | 69.3% |
| **Five-year ridge with richer features** | **55.1%** | **58.5%** | **70.7%** |
| Huber regression with richer features | 49.6% | 65.7% | 62.6% |
| Small boosted decision stumps with richer features | 41.2% | 67.8% | 53.5% |

The richer ridge adds 30- and 90-session relative returns, the share of sessions with rising prices, estimated value traded compared with typical and peer trading, a short-to-long volatility ratio, and how unusual the bank's return is relative to its own recent history. The model uses the same ridge setup and five-year training window as the incumbent. The new inputs were tested as a group, so the result does not isolate which one helped.

The richer ridge produced **606 wins versus 590** in 2023–2026. It rescued 43 misses while losing 27 previous wins, and selected NTB on 475 of those dates versus 491 for the incumbent. The equal-year mean excess price return rose from about **3.6% to 4.0%** in the recent period. On the earliest dates, the new ridge won **585 versus 589** when every date received equal weight, despite its higher equal-year result. In 2026 it won **123/152**, versus **128/152** for the incumbent and **131/152** for the laggard.

## Non-overlapping windows and confidence filtering

| Preset quarterly schedule, later periods | Dates | Existing ridge wins | Richer ridge wins |
| --- | ---: | ---: | ---: |
| Jan / Apr / Jul / Oct | 20 | 13 | 13 |
| Feb / May / Aug / Nov | 22 | 13 | 13 |
| Mar / Jun / Sep / Dec | 21 | 14 | 14 |

Each schedule excludes overlapping windows within itself, while the schedules overlap with one another. The date-level gain did not raise the hit count on these schedules. None of the ten tested variants passed both the all-block and scheduled improvement requirements. The experiment is retrospective, and the feature follow-up was prompted by the earlier result.

A separate test took the incumbent's pick only when its top score led the second score by at least a threshold calculated from earlier predictions. This retained **434/870** recent dates. Ridge scored **78.4%** and the 60-session rule scored **72.1%** on those same dates, using equal-year rates. It is a conditional result, with 436 dates skipped. In 2020–2022 the filtered ridge scored **59.5%** on retained dates and the stronger 5-session laggard scored **63.0%**. This check did not establish reliable improvement from filtering.

## Reproduce

From the CSE Bank Ranking project root:

    OPENBLAS_NUM_THREADS=1 uv run --frozen python -m research.three_month_improvement.run
    OPENBLAS_NUM_THREADS=1 uv run --frozen python -m research.three_month_improvement.verify

The verification checks all 30,979 matched outcomes, training and switch cutoffs, the confidence filter's past-only threshold, and the new features against two truncated snapshots.

[Protocol](PROTOCOL.md) · [All block scores](block_scores.csv) · [Yearly scores](yearly_scores.csv) · [Scheduled scores](scheduled_scores.csv) · [Confidence filter metrics](selective_results.csv)
