# Three-month CSE bank ranking

The final model is **Partial Least Squares regression with eight components**. SHAP ranks the 23 numeric inputs using each training fold. The reduced model uses the 12 highest-ranked numeric inputs and the bank's encoded identity. The forecast ranks each of the five banks by its estimated price return over three calendar months minus the average return of the other four.

## Data and evaluation

The local CSE snapshot runs through **19 November 2026**. The inputs come from historical closing prices and trading volume for five voting shares. The pipeline flags major capital actions and abrupt price changes, then scores forecast dates with usable histories and completed outcomes. Monthly fits use only outcomes that matured before the cutoff. Imputation, scaling, bank encoding and SHAP feature selection are fitted inside each training window. [Data provenance](data/raw/)

A peer hit means the chosen bank exceeded the average price return of its four peers, including cases where the selected bank itself fell. The 60-session laggard picks the bank with the weakest trailing 60-session price return.

| Historical period | PLS with SHAP | Full PLS | Tuned ridge | 60-session laggard |
| --- | ---: | ---: | ---: | ---: |
| 2012–2018 | 573/1,144 | 577/1,144 | 592/1,144 | 596/1,144 |
| 2020–2022 | 227/369 | 223/369 | 212/369 | 164/369 |
| 2023–2026 | 626/870 | 624/870 | 620/870 | 556/870 |

The selected model won on **71.95% of the 870 recent dates**. Averaging each year's hit rate with equal weight gives **73.13%**, versus **65.92%** for the laggard. The exact-winner rate was **38.39%** and the best bank was in the model's top two **55.29%** of the time. The return errors were **6.84 percentage points MAE** and **9.11 percentage points RMSE**. A zero peer-excess forecast had smaller corresponding errors of **6.19** and **8.49** points. The evidence is stronger for ranking than for estimating the size of the price-return difference.

| Quarterly schedule | PLS with SHAP | Full PLS | 60-session laggard |
| --- | ---: | ---: | ---: |
| 1 | 14/20 | 14/20 | 11/20 |
| 2 | 14/22 | 14/22 | 8/22 |
| 3 | 16/21 | 15/21 | 13/21 |

The windows do not overlap within a quarterly schedule. The schedules can overlap with each other. The laggard led in 2024 and in the scored part of 2026. PLS picked NTB on 513 of the 870 recent dates. Neighboring daily forecasts often share outcome windows, and the archive informed model selection. The results describe a historical backtest. Returns exclude dividends and trading costs.

## SHAP and LIME

SHAP reduced 23 numeric inputs to 12 and yielded two extra recent peer wins over full PLS. The reduced model gave up four wins in 2012–2018 and had somewhat larger numerical return errors in 2023–2026. LIME approximates an individual PLS score near a single input row. The dashboard offers both explanations. [Feature comparison and sensitivity results](research/resource_variations/RESULTS.md)

[Build notebook](PLS%20Walkthrough.ipynb) · [Viva figures](viva-charts/) · [Live model evidence](https://chirana07.github.io/cse-bank-ranking/#evidence) · [Earlier horizon study](research/earlier_horizons/RESULTS.md)
