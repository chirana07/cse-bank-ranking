# CSE input provenance

The research pipeline reads local price and volume records from `prices.csv` and corporate-action records from `corporate_actions.csv`. The snapshot covers five voting shares through 19 November 2026. The ensemble pipeline trains from the [published feature dataset](../published/README.md).

The [archive price manifest](price_sources.csv) and [corporate-action manifest](action_sources.csv) record the pinned upstream file URLs and SHA-256 checksums. The upstream price lists cover the historical observations through 2025. The underlying records originated with the Colombo Stock Exchange. [Archive and coverage notes](https://github.com/TradeIQ-CSE/cse-dataset/blob/7903c390c1b94e050e62440e32b6a5b2d0c399e7/docs/historical_data.md)

The 2026 prices use saved CSE company chart responses. The original request uses a POST to the chart endpoint with `stockId` and `period=5`. The [chart manifest](cse_chart_sources.csv) records each voting symbol, stock ID, retained date range and SHA-256 of the saved JSON. Chart responses can change as new observations arrive. The hashes identify the saved responses used for this release. [Colombo Stock Exchange](https://www.cse.lk/)
