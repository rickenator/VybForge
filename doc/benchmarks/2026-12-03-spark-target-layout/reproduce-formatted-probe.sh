#!/usr/bin/env bash
set -euo pipefail
root=$(mktemp -d /tmp/vybforge-dflash-frozen.XXXXXXXX)
work=$(cat /tmp/vybforge-batched-experts.path)
git -C "$work" worktree add --detach "$root" "$1"
cd "$root"
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
make -j3 -f native/Makefile VYB="$compiler" glm53-ptx
base="$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201"
bash scripts/device_dflash_context_probe.sh dflash-formatted-probe-v1  -  "$base/device-dflash-formatted-probe-v1"
