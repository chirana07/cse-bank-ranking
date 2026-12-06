# Earlier model and horizon comparison

This earlier study selected a **20-trading-session shallow tree**. The current demo uses the three-month PLS candidate. [Current results](research/resource_variations/RESULTS.md) It had the cleanest balance between earlier results, later matched results against the strongest rule and the non-overlapping check. Its advantage was small. The research uses bank price returns, which exclude dividend income and trading costs.

| Horizon | Shortlisted model | 2023–2026 model win rate | Strongest simple rule | Matched dates | Maximum disjoint windows |
|---|---|---:|---:|---:|---:|
| 5 trading sessions | Recency-weighted ridge | 56.0% | 55.2% | 919 | 185 |
| 10 trading sessions | Recency-weighted ridge | 56.7% | 54.9% | 924 | 93 |
| 15 trading sessions | SHAP-selected ridge | 58.0% | 58.1% | 918 | 62 |
| **20 trading sessions** | **Shallow decision tree** | **59.0%** | **58.3%** | **914** | **46** |
| 30 trading sessions | Logistic regression | 55.2% | 58.4% | 904 | 31 |
| 3 calendar months | Ridge with bank one-hot features | 68.6% | 65.9% | 870 | 15 |
| 6 calendar months | SHAP-selected ridge | 59.9% | 55.1% | 807 | 7 |
| 12 calendar months | Ridge with bank one-hot features | 86.3% | 52.1% | 690 | 3 |

Within a horizon, models and rules are matched on identical forecast dates. Across horizons, dates differ because outcomes mature at different times and can cross different gaps and corporate actions. The win rates average years equally. The 12-month row has no 2026 outcomes and no earlier common comparison with the recent-data models. Its 690 daily origins span at most three disjoint price windows. The 3- and 6-month shortlisted models trailed their rules in the earlier block.

The shortlist ranks a model by its weakest result across the earlier lift, the later lift versus the strongest recent rule, and the median lift across later decision schedules. Models get preference when they lead in both daily blocks, the schedule median is at least zero, at least one schedule improves, and minimum period counts are met. The earlier block comprises origins from 2020–2022 with targets completed by the end of 2022. The later block starts in 2023 and uses the existing saved snapshot. The current choice was informed by these historical results and needs prospective verification.

On the 894 later origins shared by all five trading-session horizons, the 20-session tree scored 60.0% versus 57.9% for the 60-session laggard. This was the highest model hit rate on those shared origins. The horizon shortlist and scheduled checks were the selection procedure. This shared-date result is a sensitivity check.

## What happens at 20 trading sessions

The model flags whether each bank is likely to beat the average price return of the other four banks, then ranks the five model scores. Earlier, the tree was **54.9%** versus **54.1%** for the strongest earlier rule. Later, it won **539 of 914** choices versus **533 of 914** for the 60-session laggard rule. Compared with that rule, the tree changed 205 picks, gaining 68 wins and losing 62. The stricter exact-winner rate for the tree was 24.7%.

Each later schedule below starts from a different offset. Within a schedule no price-return interval overlaps with the next one. The three schedules themselves overlap, so their outcomes are reported separately.

| Scheduled comparison | Scored periods | Tree wins | 60-session laggard wins |
|---|---:|---:|---:|
| First offset | 46 | 29 | 29 |
| Second offset | 46 | 25 | 25 |
| Third offset | 46 | 27 | 26 |

On the latest saved input, the November 19, 2026 close, all five probabilities tie at about 44.9%. The lower trailing 60-session return puts SEYB first. The earlier dashboard labeled this as a tiebreak so the audience can see where the ML scores end and the simple selection rule comes in.

## Does SHAP help?

SHAP explains each tree probability by decomposing it into a model reference probability and contributions by feature. The dashboard computes these values from the packaged, trained model and checks their sum for all five banks.

For feature improvement, the training pipeline calculates ridge SHAP values on training rows only, keeps the eight features with the largest mean absolute contribution, and retrains ridge on those inputs. Over the selected 20-session horizon the recent historical score improved from **56.8%** to **58.0%**, still below the strongest rule at 58.3% and the tree at 59.0%. Feature selection was run with a fresh training-only ranking each month. SHAP describes a model’s output. Correlated features can share or redistribute attribution.

[All fitted comparisons](reports/all_models.csv) · [All scheduled scores](reports/scheduled_scores.csv) · [Selection record](reports/selection.json)
