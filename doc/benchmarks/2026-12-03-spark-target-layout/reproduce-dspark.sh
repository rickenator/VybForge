#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 || ! $2 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s SOURCE_COMMIT RUN_TAG [4|8]\n' "$0" >&2
    exit 2
fi
tag=$2
width=${3:-4}
case "$width" in
    4) spec_mode=dspark; tree=1; mixed=0 ;;
    8) spec_mode=dspark-wide; tree=0; mixed=1 ;;
    *) exit 2 ;;
esac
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
export VYBFORGE_DSPARK_CHECKPOINT=/tmp/vybforge-dspark-738c283a/model.safetensors
export VYBFORGE_DFLASH2_MLP_SHARDS=1
export VYBFORGE_DEVICE_KDA_RECOMPUTE=1
export VYBFORGE_DEVICE_FFN_K4=1 VYBFORGE_DEVICE_ATTN_K4=1
export VYBFORGE_DEVICE_DENSE_SHARDS=1 VYBFORGE_DEVICE_EXL3_WARP_LOAD=1
export VYBFORGE_DEVICE_KDA_BATCH_STATE=1 VYBFORGE_DEVICE_DSA_BATCH=1 VYBFORGE_DEVICE_DSA_PANEL=1
gate="$base/device-$tag-gate"
VYBFORGE_DEVICE_GATE_TREE="$tree" VYBFORGE_DEVICE_GATE_MIXED="$mixed" VYBFORGE_DEVICE_GATE_ROWS="$width" VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
    bash scripts/device_gate_pair.sh "$tag-gate" "$gate"
for rank in 0 1; do
    cmp "$base/device-numeric-v1/rank$rank.numeric" "$gate/rank$rank.numeric"
done
trial="$base/device-$tag-http"
export VYBFORGE_DEVICE_HTTP=1 VYBFORGE_DEVICE_SPEC_MODE="$spec_mode" VYBFORGE_DEVICE_MTP_VERIFY_GPU=1
export VYBFORGE_DEVICE_ARTIFACTS="$trial"
bash scripts/device_pair.sh code 160 "$tag-http"
verify() {
    "$compiler" --module-path native/json --module-path native/tokenizer \
        --module-path "$VYB_STDLIB/network" native/host/glm_bench.vyb
}
export VYBFORGE_BENCH_PARITY_CANDIDATE_MODE=speculative
for trace in "$trial"/*.json; do
    name=${trace##*/}
    name=${name%.json}
    VYBFORGE_BENCH_WORKLOAD="${name%-*}" \
        VYBFORGE_BENCH_PARITY_GREEDY="$base/device-paired-fixed-http-v1/$name.json" \
        VYBFORGE_BENCH_PARITY_SPECULATIVE="$trace" verify >"$trial/$name.layout-parity.log"
    grep -H '^BENCH_PARITY_OK' "$trial/$name.layout-parity.log"
done
VYBFORGE_BENCH_MODE=speculative VYBFORGE_BENCH_REPORT_DIR="$trial" verify | tee "$trial/release-report.log"
