# CSE bank outperformance dataset

[Download the final model training CSV](bank_outperformance.csv). This is the dataset read directly by the CatBoost–PLS training pipeline. It contains **14,775 observations** across 2,955 eligible trading dates from **8 July 2002 to 19 August 2026**. There are five records per date, one for each voting share in the study.

| Code | Bank |
| --- | --- |
| COMB | Commercial Bank of Ceylon |
| HNB | Hatton National Bank |
| NTB | Nations Trust Bank |
| SAMP | Sampath Bank |
| SEYB | Seylan Bank |

The records are derived from Sri Lankan listed share observations and documented capital events. The source manifests give individual file URLs and hashes. The older local archive was compiled from Colombo Stock Exchange reports. The public CSV contains feature and outcome bands, with exact prices and transaction volumes excluded. [Historical archive notes](https://github.com/TradeIQ-CSE/cse-dataset/blob/7903c390c1b94e050e62440e32b6a5b2d0c399e7/docs/historical_data.md) · [Price manifest](../raw/price_sources.csv) · [Event manifest](../raw/action_sources.csv)

## Identifiers and outcomes

| Column | Meaning |
| --- | --- |
| `date` | Decision date at the observed market close, in ISO format. |
| `symbol` | Bank code. A five-column one-hot representation is created during training. |
| `trailing_rank_60` | Rank of the bank’s trailing 60-session price return among the five banks. 1 is weakest and 5 is strongest. Ties are broken by symbol. |
| `target_end` | Last observed market session at or before the three-calendar-month endpoint. |
| `matures` | Calendar date when that forecast horizon has elapsed. Training uses labels with this date strictly earlier than its monthly fit. |
| `beat_peers` | 1 when realized return exceeds the mean return of the other four banks, 0 otherwise. |
| `leader` | 1 when the bank achieved the highest realized return. Multiple banks can tie. |
| `excess_band` | Peer excess return clipped to ±40 percentage points, then rounded to an integer multiple of 2.5 percentage points. Training predicts the representative value. |

## Feature bands

Band 1 falls below the first cut. Bands 2–4 cover intervals between adjacent cuts, including the lower edge. Band 5 starts at the last cut. Band 0 indicates missing or unusable input. Returns, volatility and proportions use decimal units. Relative trading activity uses log ratios.

| Column | Quantity available by the forecast date | Cuts |
| --- | --- | --- |
| `relative_20_band` | 20-session return minus the five-bank median | −.080, −.025, .025, .080 |
| `relative_60_band` | 60-session return minus the five-bank median | −.120, −.035, .035, .120 |
| `relative_120_band` | 120-session return minus the five-bank median | −.200, −.060, .060, .200 |
| `drawdown_band` | Current price relative to the trailing 60-session high | −.250, −.120, −.060, −.020 |
| `volatility_band` | Standard deviation of daily log returns over 60 sessions | .008, .014, .022, .035 |
| `volume_band` | Five-to-60-session average volume log ratio, centered on the five-bank median | −.70, −.25, .25, .70 |
| `value_band` | Five-to-60-session median log traded value change, centered on the five-bank median | −.70, −.25, .25, .70 |
| `sector_band` | Five-bank median 60-session price return | −.120, −.040, .040, .120 |
| `up_fraction_band` | Share of usable sessions with positive returns over 60 sessions | .34, .45, .55, .66 |
| `trend_change_band` | 20-session return minus one-third of the 60-session return | −.090, −.025, .025, .090 |

## Companion files

- [Forecast calendar](forecast_calendar.csv) lists 3,648 dates eligible on input availability, used to schedule non-overlapping quarterly checks.
- [Saved scenario inputs](forecast_inputs.csv) contains the five unlabeled form presets for 19 November 2026.

## Coverage and limitations

- The dataset covers five selected voting shares. Sparse dates, flagged capital actions and unexplained discontinuities can remove samples. Market periods with good coverage receive more observations.
- Future price paths are used to decide whether an outcome is measurable. This retrospectively excludes some dates that could have generated a real-time forecast. The calendar retains input-eligible dates for scheduling before comparison to available outcomes.
- Outcomes measure price changes. Dividend income, execution costs and taxes are excluded. The banded numeric outcome has limited precision, and consecutive daily outcomes can overlap for almost three months.
- This repository documents the transformation and links the underlying manifests. The public training CSV is the input to `make repro`. [Data preparation](../../src/dataset_release.py) · [Price screening and label construction](../../src/data.py)
