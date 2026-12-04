#!/usr/bin/env bash
set -euo pipefail
source_tree=$(cat /tmp/vybforge-batched-experts.path)
root=$(mktemp -d /tmp/vybforge-moe-prefetch-frozen.XXXXXXXX)
git -C "$source_tree" worktree add --detach "$root" "$1"
cd "$root"
C=/tmp/vyb-multiline-borrow
VYB_STDLIB="$C/stdlib" make -j3 -f native/Makefile VYB="$C/build/vyb-short-circuit" glm53-ptx
base="$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201"
out="$base/device-moe-singleton-v1"
stage=/tmp/vybforge-device-moe-singleton-v1
toolchain=/srv/models/vybforge/toolchains/vyb-d78b0f69
fixture=/tmp/vybforge-device-routed-fixture-v2/layer3.bin
mkdir "$out"
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"
python3 -c '
from pathlib import Path
import sys
source = Path(sys.argv[1]).read_bytes()
stride = 3 * 16384 * 8 + 4096 * 8
row_bytes = 4096 * 8
offsets = [0, stride, 0, stride + 2 * row_bytes]
result = b"".join(source[offset:offset + row_bytes] for offset in offsets)
assert len(result) == 4 * row_bytes
Path(sys.argv[2]).write_bytes(result)
' "$fixture" "$out/inputs.bin"
bundle=$(mktemp /tmp/vybforge-device-moe-group.XXXXXXXX.tar)
ptx=(native/build/{glm_bf16_row,layer,glm_shared_ffn,glm_route_select,exl3,exl3mv,glm_exl3_stage,glm_exl3_stage_pair,glm_exl3_stage_trellis,glm_exl3_stage_fused,glm_exl3_stage_fused_wide,glm_exl3_stage_fused_reduce,glm_exl3_stage_fused_reduce2}.ptx)
tar -cf "$bundle" native/{tensor,glm53,torchload,json}/*.vyb native/host/test_glm_device_moe_batch.vyb \
    native/exl3/map.bin "${ptx[@]}" -C "$out" inputs.bin
sha256sum "$bundle" "${ptx[@]}" "$out/inputs.bin" >"$out/input.sha256"
exec 8>/tmp/vybforge_tppair.lock
flock -w 3600 8
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
for node in "${nodes[@]}"; do
    ssh -o ConnectTimeout=5 "$node" "mkdir $stage"
    scp -q "$bundle" "$node:$stage/input.tar"
    ssh -o ConnectTimeout=5 "$node" "cd $stage && tar -xf input.tar"
done
pids=()
for rank in 0 1; do
    ssh -o ConnectTimeout=5 "${nodes[rank]}" \
        "cd $stage && timeout -k 15s 360s env VYB_STDLIB=$toolchain/stdlib VYBFORGE_MOE_PAIR_PROBE=13 VYBFORGE_MOE_BATCH_INPUT=$stage/inputs.bin VYBFORGE_DEVICE_EXL3_STAGE=dedicated RANK=$rank PORT=18510 NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 NCCL_SOCKET_IFNAME=enp1s0f0np0 $toolchain/build/vyb --module-path native/glm53 --module-path native/tensor --module-path native/json --module-path native/torchload --module-path $toolchain/stdlib/network --module-path $toolchain/bindings/cuda native/host/test_glm_device_moe_batch.vyb" >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
    if [[ $rank == 0 ]]; then sleep 5; fi
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
cat "$out"/rank{0,1}.log
exit "$rc"
