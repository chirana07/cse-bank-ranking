# Improve the three-calendar-month ranking

Retain the fixed CSE dataset through 19 November 2026, three-month target, eligibility rules, comparison blocks and schedules from the previous experiment. A hit means the selected bank beats the average terminal price return of the other four banks. Compare on the same 2,383 scored dates. Freeze the five-year ridge with one-hot bank identity as the main incumbent and the 60-session laggard as the simple benchmark. Fit monthly using only outcomes whose planned calendar target dates have passed. Keep missing observations, volume and screening rules as in the preceding study.

## Changes to try

- Reduce the bank one-hot feature scale from 1 to 0.5, so its coefficients are penalized more strongly. This tests reliance on bank identity.
- Weight five-year training observations by their recency using an 18-month half-life. In another fit, give each completed origin quarter the same total weight so a cluster of daily origins contributes less.
- Use regularized logistic regression with one-hot bank identity to directly estimate a peer win, using the same trailing five-year features.
- Add two simple context interactions to trailing five-year ridge, associating recent relative rank with recent sector direction and spread across the banks.
- Average the ridge and laggard ranks with equal weights, with a tie favoring the incumbent ridge.
- Fit a small logistic switch that learns from the past difference between the incumbent ridge and laggard. Train on earlier out-of-time forecasts whose labels have matured and where exactly one pick succeeded. Switch away from ridge only when the switch model estimates at least 65% probability that the rule is the winner, conditional on exactly one winning. Use the ridge while the historical switch sample has fewer than 60 disagreement cases. Do not treat the switch score as a calibrated probability.

Compare every method on the previous 2012–2018, 2020–2022 and 2023–2026 scored cohorts. An improvement merits priority if it beats the incumbent's equal-year accuracy in all three blocks and beats it in at least two of the three later scheduled comparisons. Show the development-leading model and clearly label any narrower historical wins. The periods have already been examined and cannot supply a new holdout.

Separately test forecasting only when the gap between the top two incumbent scores is at least the median gap from the past two years of forecasts. Compute the threshold from forecasts before the current month, with at least 60 historical origins. Report the percentage of dates retained and compare both simple rules on those same dates. This is a selective-use check, and cannot be scored as though it made a pick on every date.

## Additional feature test

After the first group of variants, test a fixed group of extra trailing inputs. Use 30- and 90-session relative return, the fraction of sessions up, trading value against its own recent median and against peers, the 20-to-60-session volatility ratio, and the bank's 60-session return against its own trailing one-year distribution. Use only the same saved CSE prices and volume. Compare five-year ridge with these inputs, Huber regression to reduce sensitivity to extreme targets, and a small boosted model using 36 one-split trees. Keep the same daily and scheduled comparisons, and label this as a follow-up group prompted by the first run.
