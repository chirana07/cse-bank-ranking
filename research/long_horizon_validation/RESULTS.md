# Retest of three- and twelve-month CSE bank rankings

**Three months has a stronger ML challenger.** Ridge regression with one-hot bank identity, trained monthly using the previous five years, beat the 60-session laggard on equal-year hit rate in all three blocks and on all three later non-overlapping schedules. The advantage varied by year. The follow-up was informed by the first historical comparison.

**Twelve months now has more separate test periods.** The original price screen permits up to seven non-overlapping matched test windows. Adjusting six documented stock splits raised this to ten, with nine scored in the longest of the preset monthly schedules. The archived experiment confirms that the earlier 86.3% result describes a strong recent stretch. Annual model leadership changed across the longer history.

## Three calendar months

A win means the chosen bank's return to the calendar endpoint beats the average of the other four banks. Models are fitted monthly using only prior forecasts whose planned target date already passed. The 60-session laggard picks the weakest bank by trailing 60-session price return. These figures use matched origins and give each included year equal weight.

| Test block | Dates | 60-session laggard | Five-year ridge with bank identity | Wins, ridge vs rule |
| --- | ---: | ---: | ---: | ---: |
| 2012–2018 | 1,144 | 51.2% | **54.4%** | 589 vs 596 |
| 2019–2022 | 369 | 41.3% | **56.1%** | 199 vs 164 |
| 2023–2026 | 870 | 65.9% | **69.3%** | 590 vs 556 |

The earliest block is sensitive to how dates are weighted. Giving each year equal weight favors the ridge in that block, and counting each date equally favors the rule by seven wins. The ridge led in **7 of the 13 scored years**, including 2023 and 2025. It lost in 2024 and narrowly lost in 2026, **128/152 vs 131/152**. The named challenger came from a follow-up based on the early comparison, after the first seven variants had failed the consistency check. Its performance is additional historical evidence using the same archive.

For the later comparison blocks, the quarterly origin schedules choose the first qualifying date in the relevant calendar month with the previous planned target already reached. The dates were decided before outcomes could be checked, and unscorable windows were left out of the win denominator. Each schedule has non-overlapping return windows, while the schedules overlap with one another.

| Quarterly start months | Five-year ridge | 60-session laggard |
| --- | ---: | ---: |
| January, April, July, October | **13/20** | 11/20 |
| February, May, August, November | **13/22** | 8/22 |
| March, June, September, December | **14/21** | 13/21 |

The 2012–2018 schedules went the other way in two of three calendars. Both the four-year and six-year fits with bank identity led the laggard in the three daily-date blocks and all three later schedules. Their recent equal-year rates were **68.7%** and **66.7%**. The five-year ridge without bank identity hit **61.0%** in the same recent block. In this model, recent training and bank identity worked better together than either expanding one-hot training or a rolling window without identity. [Yearly results](three_month_years.csv) · [Quarterly schedules](three_month_scheduled_scores.csv) · [Nearby training windows](rolling_window_sensitivity.csv)

## Twelve calendar months

The previous one-year comparison used 690 recent daily origins that fit into at most three separate 12-month test windows. This experiment lets the models start as soon as at least 100 daily training origins and two full separate training windows had matured. Early outcomes needed for training do not count as tests.

| Annual price treatment | First scored ML origin | Matched daily origins | Maximum non-overlapping test periods | Most scored in one preset schedule |
| --- | --- | ---: | ---: | ---: |
| Original strict action screen | 2 January 2014 | 1,287 | **7** | 6 |
| Correct only documented stock splits | 2 January 2012 | 1,953 | **10** | 9 |

The maximum is a coverage ceiling chosen after checking which paths qualify. A preset schedule establishes decisions in advance. For example, the January schedule under the split correction scored six windows before 2023 and three starting in 2023 or later, for nine non-overlapping windows. The annual expanding one-hot model won **4/6** before 2023 and **1/3** later. The 60-session laggard won **4/6** and **3/3** on those same windows. Across matched daily origins in this split-corrected comparison, the expanding one-hot model fell from **66.0%** before 2023 to **25.9%** later. The laggard was **47.5%** and **49.0%**. Other simple models also failed to beat the laggard in both blocks.

Picking NTB every time would have won **94.7%** across the 2023–2025 annual origins when weighting years equally. That hindsight rule scored **43.2%** on the added earlier, split-corrected sample. The old 2017-onward one-hot ridge scored 86.3% on the original recent cohort, in which it selected NTB on every 2024 and 2025 origin. The concentration check shows how one sustained stretch can produce hundreds of daily wins.

Only verified subdivisions are adjusted. For example, Sampath's March 2021 one-for-three split multiplied the comparable close by three from the exchange effective date forward. The raw last-to-first quote dropped about 66.6%, while the split-comparable change was about +0.2%. Rights and bonus issues and unexplained price discontinuities are still screened. The target remains price return and does not add dividends or transaction costs. [Split audit and CSE source files](split_adjustment_audit.csv) · [Sampath's CSE filing](https://cdn.cse.lk/cmt/announcement_portal_prod/CSE%20Letter_36280055794360.pdf#page=1) · [Annual matched scores](annual_split_adjusted_blocks.csv) · [Annual scheduled decisions](annual_split_adjusted_scheduled_origins.csv)

## Reproduce

Run these commands from the CSE Bank Ranking project root.

    OPENBLAS_NUM_THREADS=1 uv run --frozen python -m research.long_horizon_validation.compare
    OPENBLAS_NUM_THREADS=1 uv run --frozen python -m research.long_horizon_validation.window_sensitivity
    OPENBLAS_NUM_THREADS=1 uv run --frozen python -m research.long_horizon_validation.verify

The experiment uses the app's saved public dataset and processed labels. It independently recalculates the returns from source prices, checks fitting dates and monthly cutoffs, and matches the original published one-hot picks against their later archive dates. The comparison and outputs are separate from the app and DVC stages.

[Protocol](PROTOCOL.md) · [Complete coverage counts](coverage.json)
