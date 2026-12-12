#!/bin/bash
# Builds the Metal port (main.mm, shaders compiled at run time from set_intersection_metal.metal) and checks the
# full output against the CPU: random 1M inputs with the 512 x 15 tile and with the 256 x 15 fallback, and the
# 16M e6 file if it is present. Needs only the Xcode command line tools (xcode-select --install).
#
# Usage: bash metal_port/build_metal_mac.sh
# Output: metal_port/bin/set_intersection_metal
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
command -v clang++ > /dev/null || { echo "clang++ not found: run xcode-select --install"; exit 1; }
mkdir -p "$HERE/bin"
clang++ -std=c++17 -O2 -fobjc-arc -Wall -framework Metal -framework Foundation -I"$HERE" \
    "$HERE/main.mm" -o "$HERE/bin/set_intersection_metal"
echo "built $HERE/bin/set_intersection_metal"

EXE="$HERE/bin/set_intersection_metal"
SHADER="$HERE/set_intersection_metal.metal"
show() { grep -E '^\[device\]|^\[kernel\]|^Tick|WARNING|PASSED|FAILED|Result size|Kernel total'; }
for nt in 512 256; do
    echo "--- check: random 1M + 1M, --nt $nt"
    "$EXE" --shader "$SHADER" --sizeA 1000000 --sizeB 1000000 --warmup 1 --iters 3 --validate --nt "$nt" | show
done
if [ -s "$ROOT/public/data/A_16e6.bin" ] && [ -s "$ROOT/public/data/B_16e6.bin" ]; then
    echo "--- check: 16M e6 files"
    "$EXE" --shader "$SHADER" --fileA "$ROOT/public/data/A_16e6.bin" --fileB "$ROOT/public/data/B_16e6.bin" \
        --warmup 2 --iters 5 --validate | show
fi
echo "build and checks OK"
