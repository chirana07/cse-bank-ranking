# CSE Bank Ranking submission

- [Public GitHub Pages dashboard](https://chirana07.github.io/cse-bank-ranking/)
- [Source repository](https://github.com/chirana07/cse-bank-ranking)
- [Executed PLS build notebook](PLS%20Walkthrough.ipynb)
- [Submission audit and viva figures](AUDIT.md)
- [Viva guide](VIVA.md)

The submitted estimator is eight-component Partial Least Squares with 12 numeric features selected by SHAP. The dashboard includes SHAP and LIME explanations. It uses a saved CSE market snapshot ending on 19 November 2026.

## Reproduce on a computer with the evaluator bundle

Extract the bundle before opening files. On macOS, double-click **Start Ranking Demo.command**. To reproduce the entire training, evaluation and tracking workflow from a terminal in the extracted folder:

```sh
uv sync --frozen
make repro
make test
make track
make serve
```

Open [the local Flask dashboard](http://127.0.0.1:8768). The trained version and metrics are stored in local MLflow. See the [viva guide](VIVA.md) for the registry browser command and demo order.

The public site displays the versioned forecast, evaluation and historical replay. The evaluator bundle contains the exact input snapshots for retraining locally, with provenance in [data/raw](data/raw/). The public code includes the stage definitions and source manifests.
