#!/bin/sh
# Explore the UI with Bombadil against the fake backend. Uses its own ports so a
# running dev setup (8000 / 5173) is left alone.
#   TIME_LIMIT=5m sh bombadil/run.sh        HEADLESS=0 to watch the browser
set -eu
cd "$(dirname "$0")/.."
API_PORT=${API_PORT:-8100}
WEB_PORT=${WEB_PORT:-5180}
OUT=${OUT:-bombadil/out/trace-$(date +%Y%m%d_%H%M%S)}
mkdir -p "$(dirname "$OUT")"

(cd .. && exec env CORS_ORIGINS="http://127.0.0.1:$WEB_PORT" .venv/bin/python -m devtools.cli serve --port "$API_PORT") &
API_PID=$!
VITE_API_BASE_URL="http://127.0.0.1:$API_PORT" npx vite --host 127.0.0.1 --port "$WEB_PORT" --strictPort >/dev/null &
WEB_PID=$!
cleanup() {
  kill $API_PID $WEB_PID 2>/dev/null || true
  # npx/vite spawn children; make sure nothing keeps the ports.
  lsof -ti -i "tcp:$API_PORT" -i "tcp:$WEB_PORT" 2>/dev/null | xargs kill 2>/dev/null || true
}
trap cleanup EXIT INT TERM

for i in $(seq 1 60); do
  curl -sf "http://127.0.0.1:$API_PORT/health" >/dev/null && curl -sf "http://127.0.0.1:$WEB_PORT" >/dev/null && break
  sleep 1
done

HEADLESS_FLAG=""
[ "${HEADLESS:-1}" = "1" ] && HEADLESS_FLAG="--headless"
npx bombadil browser test $HEADLESS_FLAG \
  --time-limit "${TIME_LIMIT:-2m}" \
  --exit-on-violation \
  --output-path "$OUT" \
  "http://127.0.0.1:$WEB_PORT" bombadil/spec.ts
