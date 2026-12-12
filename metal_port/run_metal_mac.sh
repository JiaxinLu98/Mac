#!/bin/bash
# Metal native baseline on the M5 Pro: the same 2-step intersection and the same protocol as the Chrome
# micro-benchmark (apple_upload/run_browser_mac.sh micro). Every size runs in its own process: 1000 ms of unrelated
# GPU work, 10 warmup runs, 100 timed runs, then a full-output check against the CPU. One launch per call;
# apple_upload/run_all_mac.sh calls it three times.
#
# Usage: bash metal_port/run_metal_mac.sh
#   SIZES  sizes in millions, e6 (default: 1,2,4,8,16,32,64,128)
#   TAG    suffix for the log name (r1, r2, ...)
#   OUT    log directory (default: apple_logs)
# Log: $OUT/m5pro_metal_micro_<TAG>_<date>.log
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
EXE="$HERE/bin/set_intersection_metal"
[ -x "$EXE" ] || { echo "build first: bash metal_port/build_metal_mac.sh"; exit 1; }
SIZES="${SIZES:-1,2,4,8,16,32,64,128}"
OUT="${OUT:-$ROOT/apple_logs}"
DATE="$(date +%F)"
mkdir -p "$OUT"
log="$OUT/m5pro_metal_micro${TAG:+_$TAG}_$DATE.log"
{
    echo "# Metal micro-benchmark, launch ${TAG:-}, $(date)"
    echo "# $(sw_vers -productName) $(sw_vers -productVersion) ($(sw_vers -buildVersion)), $(sysctl -n machdep.cpu.brand_string)"
    echo "# preheat 1000 ms, 10 warmup + 100 timed runs, full-output check at every size"
} >> "$log"
echo "=== Metal micro ${TAG:-} -> $(basename "$log")"

bad=0
for n in ${SIZES//,/ }; do
    A="$ROOT/public/data/A_${n}e6.bin"
    B="$ROOT/public/data/B_${n}e6.bin"
    if [ ! -s "$A" ] || [ ! -s "$B" ]; then echo "  ${n}M  missing input files"; bad=$((bad + 1)); continue; fi
    "$EXE" --shader "$HERE/set_intersection_metal.metal" --fileA "$A" --fileB "$B" \
        --preheat-ms 1000 --warmup 10 --iters 100 --validate >> "$log" 2>&1
    rc=$?
    line="$(grep "\[micro-result\].*\"dataset\":\"${n}e6\"" "$log" | tail -1)"
    check="$(echo "$line" | grep -o '"check":"[A-Z]*"' | cut -d'"' -f4)"
    tile="$(echo "$line" | grep -o '"tile":"[0-9x]*"' | cut -d'"' -f4)"
    echo "  ${n}M  ${check:-no result} (tile ${tile:-?}, exit $rc)"
    [ "$check" = PASS ] || bad=$((bad + 1))
done
if [ "$bad" -eq 0 ]; then echo "Metal ${TAG:-}: every size PASS"; else echo "WARNING: Metal ${TAG:-}: $bad size(s) did not PASS, see $log"; fi
# Always 0: a Metal problem must not stop the Chrome steps of run_all_mac.sh. The result is in the log.
exit 0
