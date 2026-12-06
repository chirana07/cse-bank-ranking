#!/bin/zsh
set -e
cd -- "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
port="${CSE_RANKING_PORT:-8768}"
url="http://127.0.0.1:$port"
if curl -fsS "$url/health" >/dev/null 2>&1; then
  open "$url"
  exit 0
fi
if ! command -v uv >/dev/null; then
  printf '%s\n' 'This demo requires uv. Install it from https://docs.astral.sh/uv/getting-started/installation/'
  exit 1
fi
if [[ ! -f artifacts_pls/dashboard.json ]]; then
  make repro-pls
fi
(
  for attempt in {1..20}; do
    if curl -fsS "$url/health" >/dev/null 2>&1; then
      open "$url"
      break
    fi
    sleep 1
  done
) &
exec uv run --frozen python -m src.app
