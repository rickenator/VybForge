#!/usr/bin/env bash
set -euo pipefail
work=$(cat /tmp/vybforge-batched-experts.path)
root=$(mktemp -d /tmp/vybforge-draft-k4-frozen.XXXXXXXX)
git -C "$work" worktree add --detach "$root" "$1"
cd "$root"
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
make -j3 -f native/Makefile VYB="$compiler" glm53-ptx

base="$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201"
export TP_DEVICE_LOCK_WAIT=7200
export TP_DFLASH_REMOTE_CHECKPOINT=/tmp/vybforge-dflash-context-dflash-context-v1/model.safetensors
export VYBFORGE_DFLASH2_MLP_SHARDS=1
bash scripts/device_dflash_context_probe.sh dflash-mlp-shards-layer-v1 \
    /tmp/vybforge-dflash2-7d74cdd/model.safetensors "$base/device-dflash-mlp-shards-layer-v1" \
    /tmp/vybforge-dflash-layer-0.fixture
for rank in 0 1; do
    grep -q "^GLM_DFLASH_LAYER_TP_EXACT rank=$rank values=32768" "$base/device-dflash-mlp-shards-layer-v1/rank$rank.log"
done

export VYBFORGE_DEVICE_BF16_LAYOUT=coalesced
export VYBFORGE_DEVICE_EXL3_STAGE=paired-fused-reduce VYBFORGE_DEVICE_HC_BALANCE=parallel
export VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded VYBFORGE_DEVICE_DSA_LAYOUT=head-sharded
export VYBFORGE_DEVICE_KDA_BETA_STAGE=products VYBFORGE_DEVICE_KDA_ROTATE=1
export VYBFORGE_DEVICE_ROUTER_STAGE=1 VYBFORGE_DEVICE_ROUTER_WARPS=1
export VYBFORGE_DEVICE_LOAD_PIPELINE=1 VYBFORGE_DEVICE_SHARED_OVERLAP=1
export VYBFORGE_DEVICE_FAST_PLAN=1 VYBFORGE_DEVICE_SHARED_SHARDS=1 VYBFORGE_DEVICE_HEAD_PACKED=1
export VYBFORGE_DEVICE_KDA_PACKED=1 VYBFORGE_DEVICE_DSA_OVERLAP=1 VYBFORGE_DEVICE_KDA_OVERLAP=1
export VYBFORGE_DEVICE_STACK_REPLAY=0 VYBFORGE_DEVICE_ROUTER_PRODUCTS=1 VYBFORGE_DEVICE_EXL3_WARP_HADAMARD=1
export VYBFORGE_DEVICE_KDA_RECOMPUTE=1 VYBFORGE_DEVICE_FFN_K4=1 VYBFORGE_DEVICE_ATTN_K4=1
export VYBFORGE_DEVICE_KDA_BATCH_STATE=1 VYBFORGE_DEVICE_DENSE_SHARDS=1 VYBFORGE_DEVICE_EXL3_WARP_LOAD=1
export VYBFORGE_DFLASH2_CHECKPOINT="$TP_DFLASH_REMOTE_CHECKPOINT" VYBFORGE_DFLASH2_MLP_SHARDS=1
export VYBFORGE_DEVICE_SPEC_MODE=dflash VYBFORGE_DEVICE_MTP_VERIFY_GPU=1

export VYBFORGE_DEVICE_ARTIFACTS="$base/device-dflash-mlp-shards-profile-v1"
VYBFORGE_DEVICE_NSYS=1 bash scripts/device_pair.sh code 40 dflash-mlp-shards-profile-v1

trial="$base/device-dflash-mlp-shards-http-v1"
export VYBFORGE_DEVICE_ARTIFACTS="$trial"
VYBFORGE_DEVICE_HTTP=1 bash scripts/device_pair.sh code 160 dflash-mlp-shards-http-v1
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
