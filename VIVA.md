# Viva walkthrough

## What the model predicts

From the date's observed price and volume history, estimate each bank's price return over three calendar months relative to the average price return of the other four. Then pick the highest score. If the selected bank falls 2% and its peers average a 5% fall, the chosen bank beat its peers by 3 percentage points. The 60-session laggard rule chooses the bank whose price performed worst over the past 60 observed trading sessions.

## Demonstration order

1. Open **Forecast**. Point out the saved date, the five bank scores, the model's pick and the rule's pick.
2. Select a bank and show **SHAP**. The reference score plus the feature contributions equals this bank's model score. **LIME** fits a small local model that approximates the PLS score for variations near this bank's inputs. Its local fit R² measures agreement with PLS.
3. Open **Model evidence**. Use the yearly chart to explain the 2024 and 2026 losses. Use the adjacent bank chart to show why NTB concentration matters. The 2023–2026 result was 626 of 870 for the reduced PLS, 624 for full PLS and 556 for the benchmark. The reduced PLS won 14/20, 14/22 and 16/21 on the three quarterly schedules. The laggard won 11/20, 8/22 and 13/21. Windows within each schedule do not overlap. The daily dates overlap, and the schedules overlap with each other.
4. Show **SHAP feature experiment**. In every historical training fold, fit the full model on 23 numeric features and bank identity, calculate mean absolute training SHAP contributions, keep the top 12 numeric features and refit. The reduced model had two extra recent hits and one extra quarterly hit against full PLS. It had four fewer hits in 2012–2018 and slightly worse numerical return error recently.
5. Open **Historical replay**. Choose a forecast date and explain what information the model had then and what became observable three calendar months later.

## Present the build notebook

[Open the executed notebook](PLS%20Walkthrough.ipynb). Start with the five-bank dataset and the chronological split. Then show the development comparison from the laggard and tuned ridge through full PLS, SHAP selection and LIME. Use the saved charts in `viva-charts/` if you need static images during the viva.

The worked timeline for the 20 February 2025 forecast shows the last training outcome on 30 January and the fit cutoff on 1 February. The forecast's own outcome matures on 20 May. To repeat the checks behind that claim, run `make audit` in the evaluator bundle. [Full audit](AUDIT.md)

## How to explain PLS

PLS builds weighted combinations of the standardized inputs. A component can combine information such as how far the bank has fallen from a recent high, how it performed against its peers and whether its volatility changed. The fitting method uses mature training outcomes to find combinations related to the target. The eight components are then used to estimate peer excess for new rows.

The regression lecture covers ridge's least-squares objective with a squared-coefficient penalty. I found no PLS coverage in the available slides and labs. The final estimator is a classical supervised regression model. Bank ticker is a category encoded as indicator columns, and the numerical features come from daily CSE prices and volumes.

The scores are intended to rank stocks. A zero peer-excess forecast was more accurate on numerical errors in this archive. The tuned model's recent exact-winner rate was 38.4%, and its recent top-two rate was 55.3%. The historical archive has already been used to choose variants. A new period is needed to confirm the ranking gain.

## MLOps demo

| Step | Command or screen | What it shows |
| --- | --- | --- |
| Prepare and evaluate | `make repro-pls` | Use the saved CSVs, screen unreliable observations, then refit monthly using only outcomes that matured before the cutoff. |
| Reproduce the graph | `uv run --frozen dvc dag pls_package` | See the stages from `prepare` through `pls_backtest` and `pls_package`. DVC records dependencies and outputs in `dvc.lock`. |
| Test | `make test` | Check the earlier pipeline and the new model and app contracts. Run `make repro` first on a fresh project. |
| Track and register | `make track` | Log parameters, historical metrics and file hashes in MLflow. Reload the sklearn estimator, verify its predictions and point the `candidate` alias at that version. |
| Serve | `make serve` | Open the saved forecast and explanations on the local dashboard. |

The banking marketing workshop uses a versioned DVC pipeline, experiment logging in MLflow, a model registry, and a Codespaces environment. The CSE demo applies those same ideas to a chronological price backtest. Its local SQLite MLflow store works for the viva without credentials. GitHub Pages hosts the saved public dashboard. The exact market snapshot and MLflow registry are used in the local evaluator bundle. [Banking marketing workshop](https://github.com/chirana07/Mlops-banking-marketing-/tree/9f75be333f50576d49c4abe55d6509fdba44943d)
