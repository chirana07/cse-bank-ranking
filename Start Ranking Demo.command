#!/bin/zsh
set -e
cd -- "${0:A:h}"
port="${CSE_RANKING_PORT:-8768}"
url="http://127.0.0.1:$port"
serves_dashboard() {
  cmp -s docs/index.html <(curl --noproxy 127.0.0.1 -fsS --max-time 1 "$url/" 2>/dev/null)
}
if serves_dashboard; then
  open "$url"
  exit 0
fi
if curl --noproxy 127.0.0.1 -s --max-time 1 -o /dev/null "$url/"; then
  printf 'Port %s is serving another page. Close that server or set CSE_RANKING_PORT to a free port.\n' "$port" >&2
  exit 1
fi
(
  for attempt in {1..20}; do
    if serves_dashboard; then
      open "$url"
      break
    fi
    sleep 1
  done
) &
exec python3 -m http.server "$port" --bind 127.0.0.1 --directory docs
