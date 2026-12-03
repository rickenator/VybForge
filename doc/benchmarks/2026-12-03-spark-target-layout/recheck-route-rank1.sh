#!/usr/bin/env bash
set -euo pipefail
base=$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201
out="$base/device-route-sixteen-v1"
stage=/tmp/vybforge-route-sixteen-v1
toolchain=/srv/models/vybforge/toolchains/vyb-d78b0f69
launch=(timeout -k 15s 180s env "VYB_STDLIB=$toolchain/stdlib" RANK=1 "$toolchain/build/vyb"
    --module-path native/tensor --module-path "$toolchain/bindings/cuda"
    native/host/test_glm_device_route_wide.vyb)
printf -v command '%q ' "${launch[@]}"
exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
ssh -x righty.tail62b3b3.ts.net "cd $stage && $command" >"$out/rank1-local-plan.log" 2>&1
grep '^GLM_DEVICE_WIDE_ROUTE_EXACT rank=1 ' "$out/rank1-local-plan.log"
