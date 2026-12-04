#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN_TAG prefetch|deferred|target-k8|draft-projections|kda-phased|route-groups\n' "$0" >&2
    exit 2
fi
target_k8=0
draft_projections=0
kda_phased=0
workload=code
limit=40
case "$2" in
    prefetch) commit=d544f44; variant=VYBFORGE_DEVICE_HC_PREFETCH=1 ;;
    deferred) commit=a9182ee; variant=VYBFORGE_DEVICE_HC_DEFER_NORM=1 ;;
    target-k8) commit=a49e7ee; variant=VYBFORGE_DEVICE_HC_DEFER_NORM=1; target_k8=1 ;;
    draft-projections|kda-phased)
        commit=3f9f77d
        variant=VYBFORGE_DEVICE_HC_DEFER_NORM=1
        target_k8=1
        draft_projections=1
        if [[ $2 == kda-phased ]]; then commit=a408745; kda_phased=1; fi
        ;;
    route-groups)
        commit=$(git rev-parse --short=7 HEAD)
        variant=VYBFORGE_DEVICE_HC_DEFER_NORM=1
        target_k8=1
        draft_projections=1
        kda_phased=1
        workload=${VYBFORGE_BENCH_ROUTE_WORKLOAD:-code}
        case "$workload" in code|math) ;; *) exit 2 ;; esac
        limit=160
        export VYBFORGE_DEVICE_ROUTE_TRAFFIC=groups VYBFORGE_DEVICE_NSYS=0
        ;;
    *) exit 2 ;;
esac
repo=$(git rev-parse --show-toplevel)
cd "$repo"
[[ $(git rev-parse --short=7 HEAD) == "$commit" ]]
[[ -z $(git status --porcelain) ]]
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
make -j3 -f native/Makefile VYB="$compiler" glm53-ptx glm53-draft-q4-ptx
tag=$1
base=${VYBFORGE_BENCH_ARTIFACT_ROOT:-$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201}
env \
    TP_DEVICE_LOCK_WAIT=7200 \
    VYBFORGE_DEVICE_BF16_LAYOUT=coalesced \
    VYBFORGE_DEVICE_EXL3_STAGE=paired-fused-reduce \
    VYBFORGE_DEVICE_EXL3_WARP_HADAMARD=1 \
    VYBFORGE_DEVICE_EXL3_WARP_LOAD=2 \
    VYBFORGE_DEVICE_DENSE_SHARDS=1 \
    VYBFORGE_DEVICE_FFN_K4=1 \
    VYBFORGE_DEVICE_ATTN_K4=1 \
    VYBFORGE_DEVICE_HC_BALANCE=warp \
    VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded \
    VYBFORGE_DEVICE_DSA_LAYOUT=head-sharded \
    VYBFORGE_DEVICE_KDA_BETA_STAGE=products \
    VYBFORGE_DEVICE_KDA_ROTATE=1 \
    VYBFORGE_DEVICE_KDA_RECOMPUTE=1 \
    VYBFORGE_DEVICE_KDA_BATCH_STATE=1 \
    VYBFORGE_DEVICE_KDA_PACKED=1 \
    VYBFORGE_DEVICE_ROUTER_STAGE=1 \
    VYBFORGE_DEVICE_ROUTER_WARPS=1 \
    VYBFORGE_DEVICE_ROUTER_PRODUCTS=1 \
    VYBFORGE_DEVICE_LOAD_PIPELINE=1 \
    VYBFORGE_DEVICE_FAST_PLAN=1 \
    VYBFORGE_DEVICE_SHARED_OVERLAP=1 \
    VYBFORGE_DEVICE_SHARED_SHARDS=1 \
    VYBFORGE_DEVICE_HEAD_PACKED=1 \
    VYBFORGE_DEVICE_HEAD_PRECAST=1 \
    VYBFORGE_DEVICE_DSA_BATCH=1 \
    VYBFORGE_DEVICE_DSA_PANEL=1 \
    VYBFORGE_DEVICE_DSA_OVERLAP=1 \
    VYBFORGE_DEVICE_KDA_OVERLAP=1 \
    VYBFORGE_DEVICE_MTP_VERIFY_GPU=1 \
    VYBFORGE_DEVICE_STACK_REPLAY=0 \
    VYBFORGE_DFLASH2_Q4_MLP=dot \
    VYBFORGE_DFLASH2_VOCAB_Q4=1 \
    "VYBFORGE_DFLASH2_Q4_QUERY_OUTPUT=$draft_projections" \
    "VYBFORGE_DEVICE_KDA_PHASED=$kda_phased" \
    VYBFORGE_DFLASH2_CHECKPOINT=/tmp/vybforge-dflash-context-dflash-context-v1/model.safetensors \
    "VYBFORGE_DEVICE_NSYS=${VYBFORGE_DEVICE_NSYS:-1}" \
    VYBFORGE_DEVICE_SPEC_MODE=dflash \
    "$variant" "VYBFORGE_DEVICE_TARGET_K8=$target_k8" "VYBFORGE_DEVICE_ARTIFACTS=$base/$tag" bash scripts/device_pair.sh "$workload" "$limit" "$tag"

if [[ $2 == route-groups ]]; then
    trial="$base/$tag"
    for rank in 0 1; do
        grep -aq "^GLM_DEVICE_GENERATE_DONE rank=$rank emitted=$limit$" "$trial/rank$rank.log"
    done
    verify=("$compiler" --module-path native/json --module-path native/tokenizer
        --module-path "$VYB_STDLIB/network" native/host/glm_bench.vyb)
    VYBFORGE_BENCH_WORKLOAD="$workload" VYBFORGE_BENCH_MODE=speculative \
        VYBFORGE_BENCH_CLI_TOKENS="$limit" VYBFORGE_BENCH_FROM_NATIVE_LOG="$trial/rank0.log" \
        VYBFORGE_BENCH_TRACE="$trial/$workload-$limit.json" "${verify[@]}" > "$trial/trace-conversion.log"
    VYBFORGE_BENCH_WORKLOAD="$workload" \
        VYBFORGE_BENCH_PARITY_GREEDY="$repo/doc/benchmarks/2026-12-02-spark-paired-fixed-http/$workload-1.json" \
        VYBFORGE_BENCH_PARITY_SPECULATIVE="$trial/$workload-$limit.json" "${verify[@]}" | tee "$trial/parity.log"
    VYBFORGE_BENCH_EXPERT_LEFT="$trial/rank0.log" VYBFORGE_BENCH_EXPERT_RIGHT="$trial/rank1.log" \
        VYBFORGE_BENCH_EXPERT_EMITTED="$limit" "$compiler" native/host/glm_bench_expert_windows.vyb | tee "$trial/weight-bound.log"
fi
