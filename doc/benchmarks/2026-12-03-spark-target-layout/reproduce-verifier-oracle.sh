#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ || ( $2 != code && $2 != math ) ]]; then
    printf 'Usage: %s RUN_TAG {code|math}\n' "$0" >&2
    exit 2
fi
tag=$1
workload=$2
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
[[ -z $(git -C "$repo" status --porcelain) ]]
cd "$repo"
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
hash=$(sha256sum "$compiler")
[[ ${hash%% *} == 0f544e9efaaa5cc16b860e1d57ad95ac566764f4c344a4ed2775fa59911273bb ]]
make -j3 -f native/Makefile VYB="$compiler" glm53-ptx
bench=("$compiler" --module-path native/json --module-path native/tokenizer
    --module-path "$VYB_STDLIB/network" native/host/glm_bench.vyb)
greedy="$repo/doc/benchmarks/2026-12-02-spark-paired-fixed-http/$workload-1.json"
export VYBFORGE_BENCH_WORKLOAD="$workload"
line=$(VYBFORGE_BENCH_ORACLE_FROM_TRACE="$greedy" "${bench[@]}" | sed -n 's/^ORACLE_IDS=//p')
[[ -n $line ]]
export TP_DEVICE_LOCK_WAIT=7200 VYBFORGE_DEVICE_BF16_LAYOUT=coalesced
export VYBFORGE_DEVICE_EXL3_STAGE=paired-fused-reduce VYBFORGE_DEVICE_EXL3_WARP_HADAMARD=1
export VYBFORGE_DEVICE_EXL3_WARP_LOAD=2 VYBFORGE_DEVICE_EXL3_PANEL=1
export VYBFORGE_DEVICE_DENSE_SHARDS=1 VYBFORGE_DEVICE_FFN_K4=1 VYBFORGE_DEVICE_ATTN_K4=1
export VYBFORGE_DEVICE_SHARED_OVERLAP=1 VYBFORGE_DEVICE_SHARED_SHARDS=1 VYBFORGE_DEVICE_FFN_LIVE=1
export VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded VYBFORGE_DEVICE_KDA_BETA_STAGE=products
export VYBFORGE_DEVICE_KDA_ROTATE=1 VYBFORGE_DEVICE_KDA_RECOMPUTE=1 VYBFORGE_DEVICE_KDA_BATCH_STATE=1
export VYBFORGE_DEVICE_KDA_PACKED=1 VYBFORGE_DEVICE_KDA_OVERLAP=1 VYBFORGE_DEVICE_KDA_COMPACT=1
export VYBFORGE_DEVICE_KDA_LIVE=1 VYBFORGE_DEVICE_KDA_STATE_LIVE=1
export VYBFORGE_DEVICE_DSA_LAYOUT=head-sharded VYBFORGE_DEVICE_DSA_BATCH=1 VYBFORGE_DEVICE_DSA_PANEL=1
export VYBFORGE_DEVICE_DSA_OVERLAP=1 VYBFORGE_DEVICE_DSA_LIVE=1
export VYBFORGE_DEVICE_ROUTER_STAGE=1 VYBFORGE_DEVICE_ROUTER_WARPS=1 VYBFORGE_DEVICE_ROUTER_PRODUCTS=1
export VYBFORGE_DEVICE_ROUTER_LIVE=1 VYBFORGE_DEVICE_ROUTE_PREFIX=1 VYBFORGE_DEVICE_HC_LIVE=1
export VYBFORGE_DEVICE_LOAD_PIPELINE=1 VYBFORGE_DEVICE_FAST_PLAN=1
export VYBFORGE_DEVICE_HEAD_PACKED=1 VYBFORGE_DEVICE_HEAD_WIDE_PACKED=1 VYBFORGE_DEVICE_WIDE_TARGET_K8=1
export VYBFORGE_DEVICE_SPEC_MODE=lookup-sixteen VYBFORGE_DEVICE_HTTP=0 VYBFORGE_DEVICE_ORACLE_IDS="$line"
base=${VYBFORGE_BENCH_ARTIFACT_ROOT:-$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201}
out="$base/$tag"
export VYBFORGE_DEVICE_ORACLE_TRAFFIC=${VYBFORGE_BENCH_ORACLE_TRAFFIC:-0}
VYBFORGE_DEVICE_ARTIFACTS="$out" bash scripts/device_pair.sh "$workload" 160 "$tag"
for rank in 0 1; do
    grep -q "^GLM_DEVICE_ORACLE_DIAGNOSTIC rank=$rank rows=16$" "$out/rank$rank.log"
    grep -q "^GLM_DEVICE_GENERATE_DONE rank=$rank emitted=160" "$out/rank$rank.log"
done
if [[ $VYBFORGE_DEVICE_ORACLE_TRAFFIC == 1 ]]; then
    VYBFORGE_BENCH_EXPERT_LEFT="$out/rank0.log" VYBFORGE_BENCH_EXPERT_RIGHT="$out/rank1.log" \
        VYBFORGE_BENCH_EXPERT_EMITTED=160 "$compiler" native/host/glm_bench_expert_windows.vyb |
        tee "$out/oracle-weight-traffic.log"
    exit
fi
VYBFORGE_BENCH_MODE=oracle VYBFORGE_BENCH_CLI_TOKENS=160 \
    VYBFORGE_BENCH_FROM_NATIVE_LOG="$out/rank0.log" VYBFORGE_BENCH_TRACE="$out/oracle.json" \
    "${bench[@]}" | tee "$out/oracle-timing.log"
VYBFORGE_BENCH_PARITY_CANDIDATE_MODE=oracle VYBFORGE_BENCH_PARITY_GREEDY="$greedy" \
    VYBFORGE_BENCH_PARITY_SPECULATIVE="$out/oracle.json" "${bench[@]}" | tee "$out/parity.log"
