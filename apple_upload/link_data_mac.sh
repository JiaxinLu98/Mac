#!/bin/bash
# Reuses the data of the September package instead of generating and converting it again.
# Links public/data (micro-benchmark and fusion arrays) and public/fimi (ECLAT tidsets) of the old directory into
# this one.
#
# Usage: bash apple_upload/link_data_mac.sh <old webgpu_library directory>
#        bash apple_upload/link_data_mac.sh .     (only checks the data of this directory)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OLD="${1:?usage: bash apple_upload/link_data_mac.sh <old webgpu_library directory>}"
OLD="$(cd "$OLD" && pwd)"
mkdir -p "$ROOT/public"
for d in data fimi; do
    if [ -e "$ROOT/public/$d" ]; then echo "public/$d already exists, left as is"; continue; fi
    [ -d "$OLD/public/$d" ] || { echo "no $OLD/public/$d to link"; continue; }
    ln -s "$OLD/public/$d" "$ROOT/public/$d"
    echo "public/$d -> $OLD/public/$d"
done

# What the experiments read
missing=0
for r in e2 e6; do
    for n in 1 2 4 8 16 32 64 128; do
        for ab in A B; do
            [ -s "$ROOT/public/data/${ab}_${n}${r}.bin" ] || { echo "missing public/data/${ab}_${n}${r}.bin"; missing=1; }
        done
    done
done
for f in chess.dat kosarak.dat webdocs.tidsets.bin webdocs.tidsets.meta.json webdocs.items.bin webdocs.offsets.bin; do
    [ -s "$ROOT/public/fimi/$f" ] || { echo "missing public/fimi/$f"; missing=1; }
done
[ "$missing" = 0 ] && echo "all data present" || echo "generate what is missing as described in README_mac.md, section 0"
