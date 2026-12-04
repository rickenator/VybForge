#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
assembler=/usr/local/cuda/bin/ptxas
"$assembler" --version >&2
shopt -s nullglob
modules=(native/build/*.ptx)
if ((${#modules[@]} == 0)); then exit 2; fi
for module in "${modules[@]}"; do
    image="${module%.ptx}.sm121.cubin"
    "$assembler" -arch=sm_121 "$module" -o "$image"
    sha256sum "$image"
done
