# CSE input provenance

The research pipeline reads local price and volume records from `prices.csv` and corporate-action records from `corporate_actions.csv`. The snapshot covers five voting shares through 19 November 2026. The ensemble pipeline trains from the [published feature dataset](../published/README.md).

The public repository includes [price sources](price_sources.csv) and [corporate-action sources](action_sources.csv) with the upstream URLs and checksums. The historical archive files referenced in these lists are pinned to the reviewed TradeIQ-CSE revision. The underlying source records originated with the Colombo Stock Exchange. [Archive and coverage notes](https://github.com/TradeIQ-CSE/cse-dataset/blob/7903c390c1b94e050e62440e32b6a5b2d0c399e7/docs/historical_data.md)
