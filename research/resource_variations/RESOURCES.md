# What the resources contribute to the CSE assignment

| Resource or idea | Use in this project |
| --- | --- |
| Pairs trading | Translate the idea into a relative-price feature. A bank that has fallen relative to similar banks may rebound. Test fixed price ratios and rolling OLS spreads at 60, 120 and 240 sessions, both as direct rules and as extra inputs to ridge. No simulated long-short orders enter the ranking. |
| Python Charmers QuantFinance | Use the lessons on ordinary least squares, PCA, Kalman filtering, AR models and volatility as references for original features. Use the PCA residual to measure bank movement after removing its common sector movement and a Kalman filter to track moving relative price levels. The volatility model uses a fixed recursion and a trailing variance estimate. |
| Quant Developers Resources | Useful as an econometrics study index. Its notes distinguish cross-sectional, panel and time-series data. Here the panel is five banks over time, so validation preserves date order and compares the banks on the same date. The index and external examples were not treated as model code or data. |
| Kelly criterion | Helps explain why win probability and payoff size are different. The project evaluates how well past win rates and model scores predict future wins using the Brier score. The input data and target do not specify the payoff odds necessary for a Kelly sizing calculation. |
| Markowitz efficient frontier | Portfolio choice uses expected returns and covariance. Test the forecast impact of common-factor residuals and risk-normalized scores. Evaluating a frontier as a portfolio tool would require a separate allocation question, objectives and execution assumptions. |
| Black–Scholes, Monte Carlo and Natenberg | These are valuable for pricing options. The daily equity file has closing stock prices and traded volumes. It has no matching option prices, strikes or expiries from which to estimate implied volatility. The volatility experiment therefore uses observed stock price changes. |
| Market-making and order books | These methods model bid/ask orders, fills and inventories. The archive does not contain the order-book events needed for credible simulation. |

## Source material

The published pairs-trading paper studies historically matched normalized-price paths. Our rolling regressions and forecasts are an adaptation for a different question involving five CSE stocks. The screenshot's historical returns cannot establish a gain for this dataset. [Gatev, Goetzmann and Rouwenhorst](https://academic.oup.com/rfs/article-abstract/19/3/797/1646694)

The regression, PCA, Kalman, time-series and GARCH notebooks informed the feature ideas. The implementations here are original and fitted to the CSE snapshot. [Python Charmers notebooks at the reviewed revision](https://github.com/CharmersTraining/QuantFinance/tree/be90c3de548b84ae1e0a0cd7574e1ae76a08aec8/notebooks) · [Econometrics topics in Quant Developers Resources](https://github.com/cybergeekgyan/Quant-Developers-Resources/tree/main/Econometrics)

The other ideas have separate objectives and input requirements. [Kelly's paper](https://onlinelibrary.wiley.com/doi/10.1002/j.1538-7305.1956.tb03809.x) · [Markowitz on portfolio selection](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1952.tb01525.x) · [Black and Scholes](https://doi.org/10.1086/260062) · [Natenberg's book](https://www.mheducation.com/highered/mhp/product/option-volatility-pricing-advanced-trading-strategies-techniques-2nd-edition.html) · [Avellaneda and Stoikov on the limit order book](https://math.nyu.edu/inmemoriam/avellaneda/HighFrequencyTrading.pdf)
