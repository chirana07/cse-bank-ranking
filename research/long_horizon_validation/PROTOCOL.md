# Follow-up on three- and twelve-month forecasts

Use the existing five voting shares, daily public CSE prices and share volumes, and original 19 November 2026 cutoff. Keep the original close-to-close peer-average target and action screens as the primary comparison. The outcome starts on the selected origin close and ends on the last observed market close on or before the exact calendar target. It is a win when the selected bank's change is greater than the mean price change of the other four. Require at least 85% of each bank's expected sessions in the forward path, no missing run longer than 10 observed sessions, valid endpoint prices, and the existing corporate-action and discontinuity screen. Dates are the common observed market-session proxy from the saved project, and returns exclude dividend income and costs.

## Three months

Start evaluation in 2012. Use 2012–2018 to choose the challenger by equal-year peer wins. Require the full development outcomes to mature before 2019. Compare the chosen candidate with the 60-session laggard across scored origins in 2019–2022 and 2023–2026, with the middle outcomes mature before 2023. Report the previously inspected periods as historical comparisons. Also show the pre-existing one-hot ridge on its overlapping sample since its fixed 2017 training start cannot produce early scores.

Compare ordinary ridge, ridge weighted by origin quarter, a short ranked-feature logistic regression, a pairwise logistic regression, ridge with two relative-strength interactions, a fixed combination of the laggard rank and logistic rank, and a logistic override restricted to the second laggard. Also run a bank-identity-only score for context. Define consistency as a lead over the rule in all three daily-date blocks plus a lead in at least two of the three preset quarterly schedules in the combined comparison years. Show the realized peer excess return along with wins. Schedule choices use current features and training availability. Do not move unscorable origins to dates later known to be clean.

## Twelve months

Start as early as possible after at least 100 scored training origins with two non-overlapping full calendar years of matured labels. Before 2023 and from 2023 onward, test the identical model specifications across all possible clean forecast dates. Test an expanding ridge and a version with bank one-hot encoding, the same models with calendar-year-balanced loss weights where applicable, compact logistic regression and a bank-only rule estimating the average prior peer excess. Include the 60-session and historical relative-strength rules. Show a fixed NTB strategy as a diagnostic prompted by the previous annual result. It is a hindsight check for concentration. Repeat the original fixed-2017 one-hot model on its available dates only.

Count the maximum possible non-overlapping windows as a coverage ceiling. Score twelve preset schedules, one for each origin month, taking the first eligible day of that month each year after its previous planned horizon has elapsed. Retain skipped and pending windows. Schedules can overlap with one another. For the entire clean history, count distinct label periods separately from matched ML test periods, because training consumes early outcomes.

For an annual sensitivity, reconstruct comparable prices across only the documented splits whose effective dates and share ratios are available in the pinned CSE archive. Apply the cumulative shares multiplier starting on the effective trading date, and divide volume by the same multiplier. Recalculate the historical features and the exact annual target using these prices. Keep all rights and bonus screens, and flag suspicious discontinuities after the correction. Apply the same model specifications and decision schedule to this sensitivity. Do not infer undocumented adjustment factors or compare annual scores from different date sets as if they were paired.

## Time separation

Before each month's fit, use only labels whose entire planned calendar interval passed. Build features from the close at the decision date or earlier. Generate picks before joining any scored outcomes. Use training-only scaling and imputation for all fitted variants. Fit weights give dates within a calendar bucket equal weights while each represented bucket receives the same mass. Historical overlap and comparisons across many variants limit what these results can establish.

## Three-month follow-up prompted by the first comparison

The existing 2017-onward one-hot ridge led the 60-session laggard in both blocks where it was available. The cutoff prevents a direct 2012–2018 test. Run the same idea with expanding history and a rolling five-year history, and run a matching five-year ridge without bank identity. Use a minimum of 60 matured forecast origins for the rolling history and fall back to the expanding history if there are fewer. Keep the originally selected challenger and report these branches as follow-up experiments selected after observing the earlier comparison.

After evaluating the five-year branch, check four- and six-year windows on the same dates to see whether the gain depends on the chosen length. These are sensitivity analyses. Keep five years as the named candidate.
