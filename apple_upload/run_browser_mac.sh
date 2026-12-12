#!/bin/bash
# One browser experiment on the M5 Pro: headless Chrome drives Metal through WebGPU. Every Apple number in the
# paper comes from Chrome, so this is the only runner the package needs.
#
# The script starts the webpack dev server, opens Chrome with the requested benchmark, and waits for the page to
# print its end marker ([bench-done], or [eclat-done] for ECLAT). Chrome writes its console output to the log.
#
# Usage: bash apple_upload/run_browser_mac.sh <micro|fusion|fusion-e6|eclat>
#   micro      Fig 5(b): 2-step intersection, e6, 1000 ms preheat, 10 warmup + 100 timed runs per size
#   fusion     Table V: 4-step vs 2-step, e2, intersection and union, same preheat and run counts
#   fusion-e6  the e6 sentence under Table V: 4-step vs 2-step, e6, intersection only
#   eclat      Fig 7: chess, kosarak, webdocs, 3 warmup + 10 timed runs
# Environment:
#   SIZES   sizes in millions for micro and fusion (default: 1,2,4,8,16,32,64,128)
#   DS      ECLAT datasets (default: chess,kosarak,webdocs)
#   OUT     log directory (default: apple_logs)
#   TAG     suffix for the log name, so launches do not overwrite each other (r1, r2, ...)
#   PORT    dev server port (default: 8080)
#   TIMEOUT seconds to wait for the end marker (default: 3600)
#   EXTRA   extra URL parameters
# Data: public/data/{A,B}_<n>{e2,e6}.bin and the converted tidsets in public/fimi (see README_mac.md).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP="${1:-}"
SIZES="${SIZES:-1,2,4,8,16,32,64,128}"
OUT="${OUT:-$ROOT/apple_logs}"
PORT="${PORT:-8080}"
DATE="$(date +%F)"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
[ -x "$CHROME" ] || CHROME="$HOME/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
mkdir -p "$OUT"

[ -x "$CHROME" ] || { echo "Chrome not found (set CHROME=...)"; exit 1; }
command -v npm > /dev/null || { echo "npm not found: brew install node"; exit 1; }

BASE="http://localhost:$PORT/?ph=1000&w=10&n=100"
case "$APP" in
    micro)     URL="$BASE&app=micro&sizes=$SIZES"; MARK='micro-result' ;;
    fusion)    URL="$BASE&app=fusion&ops=0,2&range=e2&sizes=$SIZES"; MARK='fusion-result' ;;
    fusion-e6) URL="$BASE&app=fusion&ops=0&range=e6&sizes=$SIZES"; MARK='fusion-result'; APP="fusion_e6" ;;
    eclat)     URL="http://localhost:$PORT/?app=eclat&ds=${DS:-chess,kosarak,webdocs}&impl=inplace&w=3&n=10"; MARK='eclat-result' ;;
    *) echo "usage: bash apple_upload/run_browser_mac.sh <micro|fusion|fusion-e6|eclat>"; exit 1 ;;
esac
URL="$URL${EXTRA:-}"

[ -d "$ROOT/node_modules" ] || (cd "$ROOT" && npm install)

log="$OUT/m5pro_chrome_${APP}${TAG:+_$TAG}_$DATE.log"
serverLog="$OUT/m5pro_devserver_$DATE.log"
(cd "$ROOT" && npm run serve -- --port "$PORT" > "$serverLog" 2>&1) &
serverPid=$!
# npm leaves the webpack node process behind when its shell is killed, so the listener on the port is stopped too.
trap 'kill $serverPid $(lsof -ti tcp:$PORT -sTCP:LISTEN) 2>/dev/null || true' EXIT

echo "waiting for the dev server on port $PORT"
for _ in $(seq 120); do
    curl -sf "http://localhost:$PORT" > /dev/null && break
    sleep 1
done

profile="$(mktemp -d)"
echo "=== $APP -> $(basename "$log")"
# No --virtual-time-budget: under virtual time requestDevice() never resolves (seen on the M5 Pro). Headless Chrome
# does not exit on its own either, so it runs in the background until the page prints its end marker or TIMEOUT passes.
"$CHROME" --headless=new --disable-gpu-sandbox --enable-unsafe-webgpu \
    --user-data-dir="$profile" \
    --enable-logging=stderr --v=0 "$URL" > "$log" 2>&1 &
chromePid=$!
trap 'kill $chromePid $serverPid $(lsof -ti tcp:$PORT -sTCP:LISTEN) 2>/dev/null || true' EXIT
waited=0
until grep -q -E 'bench-done|eclat-done' "$log" 2>/dev/null; do
    kill -0 "$chromePid" 2>/dev/null || break
    [ "$waited" -ge "${TIMEOUT:-3600}" ] && { echo "  timed out after ${TIMEOUT:-3600}s"; break; }
    sleep 2; waited=$((waited + 2))
done
kill "$chromePid" 2>/dev/null || true
wait "$chromePid" 2>/dev/null || true
rm -rf "$profile"

echo "  $(grep -c "$MARK" "$log" || true) result lines in $(basename "$log")"
grep -o -E 'Lookback tile [0-9]+x[0-9]+|tile [0-9]+x[0-9]+ \(4-step\)|in-place kernel tile[^"]*' "$log" | head -1 | sed 's/^/  /' || true
if ! grep -q -E 'bench-done|eclat-done' "$log"; then
    echo "  end marker not found. Headless Chrome may not expose WebGPU on this machine."
    echo "  Run it by hand instead: npm run serve, then open $URL in Chrome and copy the console output."
    exit 1
fi
