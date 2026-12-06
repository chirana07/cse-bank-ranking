#!/bin/zsh
set -e
cd -- "${0:A:h}"
port="${CSE_RANKING_PORT:-8768}"
url="http://127.0.0.1:$port"
if curl -fsS "$url/static/ensemble_model.mjs" >/dev/null 2>&1; then
  open "$url"
  exit 0
fi
(
  for attempt in {1..20}; do
    if curl -fsS "$url/static/ensemble_model.mjs" >/dev/null 2>&1; then
      open "$url"
      break
    fi
    sleep 1
  done
) &
exec python3 -m http.server "$port" --bind 127.0.0.1 --directory docs
