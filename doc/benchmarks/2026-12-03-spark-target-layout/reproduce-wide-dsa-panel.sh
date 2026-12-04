#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN_TAG\n' "$0" >&2
    exit 2
fi
tag=$1
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
compiler_sha=0f544e9efaaa5cc16b860e1d57ad95ac566764f4c344a4ed2775fa59911273bb
actual=$(sha256sum "$compiler")
[[ ${actual%% *} == "$compiler_sha" ]]
make -j3 -f native/Makefile VYB="$compiler" glm53-ptx
base="$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201"
export TP_DEVICE_LOCK_WAIT=7200 VYBFORGE_DEVICE_BF16_LAYOUT=coalesced
export VYBFORGE_DEVICE_EXL3_STAGE=paired-fused-reduce VYBFORGE_DEVICE_HC_BALANCE=parallel VYBFORGE_DEVICE_HC_LIVE=1
export VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded VYBFORGE_DEVICE_DSA_LAYOUT=head-sharded
export VYBFORGE_DEVICE_KDA_BETA_STAGE=products VYBFORGE_DEVICE_KDA_ROTATE=1
export VYBFORGE_DEVICE_ROUTER_STAGE=1 VYBFORGE_DEVICE_ROUTER_WARPS=1
export VYBFORGE_DEVICE_LOAD_PIPELINE=1 VYBFORGE_DEVICE_SHARED_OVERLAP=1 VYBFORGE_DEVICE_FAST_PLAN=1 VYBFORGE_DEVICE_SHARED_SHARDS=1 VYBFORGE_DEVICE_HEAD_PACKED=1 VYBFORGE_DEVICE_KDA_PACKED=1 VYBFORGE_DEVICE_DSA_OVERLAP=1 VYBFORGE_DEVICE_KDA_OVERLAP=1 VYBFORGE_DEVICE_STACK_REPLAY=0 VYBFORGE_DEVICE_ROUTER_PRODUCTS=1 VYBFORGE_DEVICE_ROUTER_LIVE=1
export VYBFORGE_DEVICE_EXL3_WARP_HADAMARD=1
export VYBFORGE_DEVICE_KDA_RECOMPUTE=1
export VYBFORGE_DEVICE_FFN_K4=1 VYBFORGE_DEVICE_ATTN_K4=1
export VYBFORGE_DEVICE_ATTN_RELAY=1
export VYBFORGE_DEVICE_KDA_COMPACT=1
export VYBFORGE_DEVICE_ROUTE_PREFIX=1
export VYBFORGE_DEVICE_DENSE_SHARDS=1 VYBFORGE_DEVICE_EXL3_WARP_LOAD=1
export VYBFORGE_DEVICE_DSA_BATCH=1 VYBFORGE_DEVICE_DSA_PANEL=1 VYBFORGE_DEVICE_DSA_LIVE=1
export VYBFORGE_DEVICE_HEAD_WIDE_PACKED=1 VYBFORGE_DEVICE_FFN_LIVE=1 VYBFORGE_DEVICE_KDA_LIVE=1 VYBFORGE_DEVICE_KDA_STATE_LIVE=1
gate="$base/$tag-gate"
VYBFORGE_DEVICE_GATE_ROWS=16 VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
    bash scripts/device_gate_pair.sh "$tag-gate" "$gate"
(cd "$gate" && sha256sum -c "$repo/doc/benchmarks/2026-12-03-spark-target-layout/target-gate/numeric.sha256") |
    tee "$gate/numeric-check.log"
if [[ ${VYBFORGE_DEVICE_GATE_ACTIVE_PREFIX:-0} == 1 ]]; then exit 0; fi

export VYBFORGE_DEVICE_SPEC_MODE=lookup-sixteen
VYBFORGE_DEVICE_ARTIFACTS="$base/$tag-cli" bash scripts/device_pair.sh code 40 "$tag-cli"
bash doc/benchmarks/2026-12-03-spark-target-layout/report-wide-cli.sh "$base/$tag-cli"
VYBFORGE_DEVICE_NSYS=1 VYBFORGE_DEVICE_ARTIFACTS="$base/$tag-profile" \
    bash scripts/device_pair.sh code 40 "$tag-profile"
