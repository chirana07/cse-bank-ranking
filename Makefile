.PHONY: repro repro-pls test test-all serve track pages ablation

repro:
	OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --frozen dvc repro ensemble

repro-pls:
	OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --frozen dvc repro pls_package

test:
	python3 -m unittest discover -s tests -p test_pages_snapshot.py
	node --test tests/ensemble_pages.test.mjs

test-all: test
	uv run --frozen pytest -q

serve:
	python3 -m http.server 8768 --bind 127.0.0.1 --directory docs

track:
	MLFLOW_DISABLE_TELEMETRY=1 MLFLOW_DISABLE_AGENT_HINT=1 uv run --frozen python -m src.ensemble_tracking

pages: repro
	uv run --frozen python -m src.pages

ablation: repro
	OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --frozen python -m src.ensemble_ablation
