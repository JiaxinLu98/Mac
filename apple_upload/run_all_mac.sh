#!/bin/bash
# Runs every M5 Pro experiment of the paper in sequence: the Chrome ones and the Metal native baseline. It can be
# re-run after an interruption: finished steps are skipped.
#
#   micro_r1..r3        Fig 5(b), Chrome, 1M-64M, 3 launches
#   fusion_r1..r3       Table V (e2), Chrome, 1M-64M, 3 launches
#   fusion_e6_r1..r3    the e6 sentence under Table V, Chrome, 1M-64M, 3 launches
#   metal_r1..r3        native baseline: the same intersection in Metal (metal_port/), 1M-64M, 3 launches
#   eclat               Fig 7, Chrome, chess, kosarak, webdocs, 1 launch
#   micro_128_r1..r3, metal_128_r1..r3, fusion_128_r1..r3, fusion_e6_128_r1..r3   the 128M point of each, last
# The metal steps need metal_port/bin/set_intersection_metal (bash metal_port/build_metal_mac.sh). Without it they
# are skipped and left for a later run of this script, and the Chrome steps go on.
#
# The new 512x15 kernel covers 7,680 elements per workgroup, so 128M needs 33,334 workgroups: one 1-D dispatch,
# like 64M. The September deadlock came from the 65,535 x 2 grid of the old kernel. 128M still runs last, and only
# if the 1M-64M logs show the 512x15 tile (a 256x15 fallback would need the 2-D grid again).
#
# Guards: the GPU must be idle before every step (a hung dispatch keeps spinning after its process is killed, and
# only a reboot clears it), and a step whose log stops growing for STALL seconds counts as hung and stops the suite.
#
# Usage: bash apple_upload/run_all_mac.sh [step ...]      (no arguments: every step)
#   STALL  seconds without log output before a step counts as hung (default: 300)
#   OUT    log directory (default: apple_logs)
set -uo pipefail
set -m  # every background step gets its own process group, so a hung step can be interrupted as a whole

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OUT="${OUT:-$ROOT/apple_logs}"
STALL="${STALL:-300}"
SAFE_SIZES="1,2,4,8,16,32,64"
mkdir -p "$OUT"
RUNNER="$ROOT/apple_upload/run_browser_mac.sh"
METAL="$ROOT/metal_port/run_metal_mac.sh"

gpu_util() { ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*' | grep -o '[0-9]*$' | head -1; }

gpu_idle() {
    local busy=0
    for _ in 1 2 3 4 5; do
        [ "$(gpu_util)" -ge 50 ] && busy=$((busy + 1))
        sleep 1
    done
    [ "$busy" -lt 3 ]
}

newest_log_age() {
    local newest now
    newest="$(find "$OUT" -type f -exec stat -f %m {} + 2>/dev/null | sort -n | tail -1)"
    now="$(date +%s)"
    echo $((now - ${newest:-$now}))
}

run_step() {
    local name="$1"; shift
    if [ -e "$OUT/.done_$name" ]; then echo "[skip] $name (done)"; return 0; fi
    if [ -e "$OUT/.hang_$name" ]; then echo "[skip] $name (hung before, see $OUT/.hang_$name)"; return 0; fi
    if ! gpu_idle; then
        echo "[stop] GPU is busy before $name (device utilization $(gpu_util)%). A hung dispatch is probably still"
        echo "       spinning on it. Reboot, then run this script again."
        exit 2
    fi
    echo "[run ] $name  $(date +%T)"
    env "$@" > "$OUT/driver_$name.out" 2>&1 &
    local pid=$!
    trap 'kill -INT -- "-'"$pid"'" 2> /dev/null; exit 130' INT TERM  # Ctrl-C on the suite also stops the step
    while kill -0 "$pid" 2> /dev/null; do
        sleep 10
        if [ "$(newest_log_age)" -ge "$STALL" ]; then
            echo "[hang] $name: no log output for ${STALL}s, GPU utilization $(gpu_util)%. Interrupting."
            { date; echo "no log output for ${STALL}s, GPU utilization $(gpu_util)%"; } > "$OUT/.hang_$name"
            kill -INT -- "-$pid" 2> /dev/null; sleep 5; kill -KILL -- "-$pid" 2> /dev/null
            echo "[stop] Reboot before running anything else, then run this script again to continue."
            exit 3
        fi
    done
    wait "$pid"; local rc=$?
    sed 's/^/       /' "$OUT/driver_$name.out" | tail -3
    if [ "$rc" -ne 0 ]; then echo "[fail] $name exited with $rc, see $OUT/driver_$name.out"; exit 1; fi
    touch "$OUT/.done_$name"
    echo "[done] $name  $(date +%T)"
}

# 128M is only safe with the 512x15 tile (one 1-D dispatch). Check what the 1M-64M runs used.
tile_ok() {
    if grep -q -h 'Lookback tile 512x15' "$OUT"/m5pro_chrome_micro_r*_*.log 2>/dev/null &&
       ! grep -q -h -E 'Lookback tile 256x' "$OUT"/m5pro_chrome_micro_r*_*.log 2>/dev/null; then
        return 0
    fi
    echo "[stop] the 1M-64M micro logs do not show the 512x15 tile, so 128M would need the 2-D grid that deadlocked"
    echo "       in September. Skipping every 128M step. Send me the first lines of $OUT/m5pro_chrome_micro_r1_*.log."
    return 1
}

metal_ready() {
    [ -x "$ROOT/metal_port/bin/set_intersection_metal" ] && return 0
    echo "[skip] $1: the Metal port is not built yet (bash metal_port/build_metal_mac.sh), left for a later run"
    return 1
}

# The Metal 128M runs follow the same rule as Chrome's: only with the 512x15 tile of the 1M-64M Metal runs.
metal_tile_ok() {
    if grep -q -h '"tile":"512x15"' "$OUT"/m5pro_metal_micro_r*_*.log 2>/dev/null &&
       ! grep -q -h '"tile":"256x15"' "$OUT"/m5pro_metal_micro_r*_*.log 2>/dev/null; then
        return 0
    fi
    echo "[stop] the 1M-64M Metal logs do not all show the 512x15 tile. Skipping the Metal 128M steps."
    echo "       Send me $OUT/m5pro_metal_micro_r1_*.log."
    return 1
}

step() {
    local s="$1" r
    case "$s" in
        micro_r[123])       r=${s##*_}; run_step "$s" SIZES="$SAFE_SIZES" TAG="$r" bash "$RUNNER" micro ;;
        fusion_r[123])      r=${s##*_}; run_step "$s" SIZES="$SAFE_SIZES" TAG="$r" bash "$RUNNER" fusion ;;
        fusion_e6_r[123])   r=${s##*_}; run_step "$s" SIZES="$SAFE_SIZES" TAG="$r" bash "$RUNNER" fusion-e6 ;;
        metal_r[123])       metal_ready "$s" || return 0; r=${s##*_}; run_step "$s" SIZES="$SAFE_SIZES" TAG="$r" bash "$METAL" ;;
        eclat)              run_step "$s" bash "$RUNNER" eclat ;;
        metal_128_r[123])   metal_ready "$s" || return 0; metal_tile_ok || return 0; r=${s##*_}; run_step "$s" SIZES=128 TAG="128M_$r" bash "$METAL" ;;
        micro_128_r[123])     tile_ok || return 0; r=${s##*_}; run_step "$s" SIZES=128 TAG="128M_$r" bash "$RUNNER" micro ;;
        fusion_128_r[123])    tile_ok || return 0; r=${s##*_}; run_step "$s" SIZES=128 TAG="128M_$r" bash "$RUNNER" fusion ;;
        fusion_e6_128_r[123]) tile_ok || return 0; r=${s##*_}; run_step "$s" SIZES=128 TAG="128M_$r" bash "$RUNNER" fusion-e6 ;;
        *) echo "unknown step $s"; exit 1 ;;
    esac
}

STEPS=("$@")
if [ ${#STEPS[@]} -eq 0 ]; then
    STEPS=(micro_r1 fusion_r1 fusion_e6_r1 metal_r1 micro_r2 fusion_r2 fusion_e6_r2 metal_r2
           micro_r3 fusion_r3 fusion_e6_r3 metal_r3 eclat
           micro_128_r1 micro_128_r2 micro_128_r3 metal_128_r1 metal_128_r2 metal_128_r3
           fusion_128_r1 fusion_128_r2 fusion_128_r3 fusion_e6_128_r1 fusion_e6_128_r2 fusion_e6_128_r3)
fi
for s in "${STEPS[@]}"; do step "$s"; done
echo "all requested steps finished. logs in $OUT"
echo "pack them with: tar -czf apple_logs_a5_\$(date +%F).tar.gz -C \"$ROOT\" apple_logs"
