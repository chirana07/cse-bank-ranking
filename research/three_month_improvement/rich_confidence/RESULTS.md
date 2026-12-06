# Confidence filter for the richer three-month ridge

The filter improved the recent comparison on the dates it retained. The three-month model won **352 of 433** recent forecasts, while the 60-session laggard won **306 of 433** on exactly the same dates. The filter skipped **437 of 870** scoreable recent forecasts. Results from non-overlapping windows show a much smaller advantage and a loss in the oldest block.

## What the filter does

Rank the five banks using the richer five-year ridge and measure the gap between first and second place. Keep a forecast if its gap is at least the median gap from the previous two calendar years of forecasts. The threshold is set before the forecast month starts and uses only earlier predictions. The first 60 prior forecast origins are required before a threshold can be set. The median was fixed in advance, matching the previous confidence experiment. The gap is in predicted excess-return units. It is an ordering signal and has no probability interpretation.

## Forecasts retained and skipped

These are wins divided by retained dates. The scoreable date sets and historical labels are the same as the prior richer-ridge experiment.

| Origin period | Scoreable dates | Retained | Skipped | Richer ridge | 60-session laggard |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2012–2018 | 1,144 | 344 | 800 (69.9%) | 175/344 (50.9%) | **185/344 (53.8%)** |
| 2020–2022 | 369 | 202 | 167 (45.3%) | **100/202 (49.5%)** | 93/202 (46.0%) |
| 2023–2026 | 870 | 433 | 437 (50.2%) | **352/433 (81.3%)** | 306/433 (70.7%) |

The recent group has 934 feature-eligible origins before the eventual outcome screen. The model would have retained 487 and passed over 447. Of the 487 retained, 54 were pending, excluded by the clean price-path checks or unavailable for this comparison. In 2026 alone, the filtered model won **98/115** against **105/115** for the rule. Applying the rule every time the recent filter abstained would have produced 602 total wins on the 870 dates, compared with 606 for taking every richer-ridge pick. [By-year results](daily_by_year.csv) · [All opportunities, including unscored dates](coverage_all_origins.csv)

## Separate three-month windows

I applied the confidence filter to the same previously fixed quarterly calendars. Within each schedule the returns do not overlap, and a skipped date remained skipped. Different schedules can cover parts of the same market period.

| Preset schedule, 2020–2026 | Scoreable | Retained | Skipped | Ridge wins | Laggard wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jan / Apr / Jul / Oct | 20 | 12 | 8 | 9 | 9 |
| Feb / May / Aug / Nov | 22 | 12 | 10 | **8** | 4 |
| Mar / Jun / Sep / Dec | 21 | 7 | 14 | **4** | 3 |

In the 2012–2018 block the model lost two calendars and tied one. As a secondary check, I took the first confident forecast after each three-month hold ended, regardless of whether the previous outcome was scoreable. On this single non-overlapping timeline, the ridge won **4/12 vs 5/12** in 2012–2018, **4/7 vs 2/7** in 2020–2022 and **11/14 vs 10/14** in 2023–2026.

The result supports keeping the filter as a research option. Its usefulness was stronger on recent dates, and its advantage over separate windows was small and varied by period. [Preset schedules by period](scheduled_by_period.csv) · [One confidence-triggered timeline](confidence_triggered_origins.csv)

## Reproduce

Run from the CSE Bank Ranking project root.

    OPENBLAS_NUM_THREADS=1 uv run --frozen python -m research.three_month_improvement.rich_confidence

The script reconstructs the original richer ridge's score and top pick for each of the 2,383 scoreable dates, checks the monthly training cutoff, and applies the confidence calculation before joining outcomes. [Scored decisions](daily_scored.csv) · [All fixed scheduled origins](scheduled_origins.csv)
