.PHONY: repro repro-pls test serve track

repro:
	OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --frozen dvc repro

repro-pls:
	OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --frozen dvc repro pls_package

test:
	uv run --frozen pytest -q

serve:
	uv run --frozen python -m src.app

track:
	MLFLOW_DISABLE_TELEMETRY=1 MLFLOW_DISABLE_AGENT_HINT=1 uv run --frozen python -m src.tracking

.PHONY: pages audit
pages: repro-pls
	uv run --frozen python -m src.pages

audit:
	OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --frozen python -m src.audit_pls
