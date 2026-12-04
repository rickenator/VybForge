#!/usr/bin/env bash
set -euo pipefail
root=$(mktemp -d /tmp/vybforge-integrated-frozen.XXXXXXXX)
work=$(cat /tmp/vybforge-batched-experts.path)
git -C "$work" worktree add --detach "$root" "$1"
cd "$root"
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
make -j3 -f native/Makefile VYB="$compiler" glm53-ptx
base="$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201"
export TP_DEVICE_LOCK_WAIT=7200 VYBFORGE_DEVICE_BF16_LAYOUT=coalesced
export VYBFORGE_DEVICE_EXL3_STAGE=paired-fused-reduce VYBFORGE_DEVICE_HC_BALANCE=parallel
export VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded VYBFORGE_DEVICE_DSA_LAYOUT=head-sharded
export VYBFORGE_DEVICE_KDA_BETA_STAGE=products VYBFORGE_DEVICE_KDA_ROTATE=1
export VYBFORGE_DEVICE_ROUTER_STAGE=1 VYBFORGE_DEVICE_ROUTER_WARPS=1
export VYBFORGE_DEVICE_LOAD_PIPELINE=1 VYBFORGE_DEVICE_SHARED_OVERLAP=1 VYBFORGE_DEVICE_FAST_PLAN=1 VYBFORGE_DEVICE_SHARED_SHARDS=1 VYBFORGE_DEVICE_HEAD_PACKED=1 VYBFORGE_DEVICE_KDA_PACKED=1 VYBFORGE_DEVICE_DSA_OVERLAP=1 VYBFORGE_DEVICE_KDA_OVERLAP=1 VYBFORGE_DEVICE_STACK_REPLAY=0 VYBFORGE_DEVICE_ROUTER_PRODUCTS=1
export VYBFORGE_DEVICE_EXL3_WARP_HADAMARD=1
export VYBFORGE_DFLASH2_CHECKPOINT=/tmp/vybforge-dflash-context-dflash-context-v1/model.safetensors
export VYBFORGE_DEVICE_KDA_RECOMPUTE=1
export VYBFORGE_DEVICE_FFN_K4=1 VYBFORGE_DEVICE_ATTN_K4=1
export VYBFORGE_DEVICE_KDA_COMPACT=1
export VYBFORGE_DEVICE_ROUTE_PREFIX=1
export VYBFORGE_DEVICE_DENSE_SHARDS=1 VYBFORGE_DEVICE_EXL3_WARP_LOAD=1
gate="$base/device-lookup-sixteen-prefix-gate-v1"
VYBFORGE_DEVICE_GATE_ROWS=16 VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
    bash scripts/device_gate_pair.sh lookup-sixteen-prefix-gate-v1 "$gate"
for rank in 0 1; do
    cmp "$base/device-numeric-v1/rank$rank.numeric" "$gate/rank$rank.numeric"
done
export VYBFORGE_DEVICE_SPEC_MODE=lookup-sixteen
export VYBFORGE_DEVICE_ARTIFACTS="$base/device-lookup-sixteen-prefix-cli-v1"
bash scripts/device_pair.sh code 40 lookup-sixteen-prefix-cli-v1
