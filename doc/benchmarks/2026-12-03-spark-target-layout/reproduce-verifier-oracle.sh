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
if [[ ${VYBFORGE_BENCH_ORACLE_HEAD_INTERVAL:-0} == 1 ]]; then
    mma_toolchain=$(cat /tmp/vyb-dflash-mma.path)
    hash=$(sha256sum "$mma_toolchain/build/vyb")
    [[ ${hash%% *} == c1b185f93276be38cadd41a4095a5508d2e5127397f24355a3e6634c90a574e9 ]]
    VYB_STDLIB="$mma_toolchain/stdlib" make -f native/Makefile VYB="$mma_toolchain/build/vyb" glm53-head-interval-mma-ptx
    export VYBFORGE_DEVICE_HEAD_INTERVAL=1
fi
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
export VYBFORGE_DEVICE_ROUTER_INTERVAL=${VYBFORGE_BENCH_ORACLE_ROUTER_INTERVAL:-0}
export VYBFORGE_DEVICE_EXL3_PANEL_THREADS=${VYBFORGE_BENCH_ORACLE_EXL3_THREADS:-256}
[[ $VYBFORGE_DEVICE_ROUTER_INTERVAL == 0 || $VYBFORGE_DEVICE_ROUTER_INTERVAL == 1 ]]
[[ $VYBFORGE_DEVICE_EXL3_PANEL_THREADS == 128 || $VYBFORGE_DEVICE_EXL3_PANEL_THREADS == 256 ]]
export VYBFORGE_DEVICE_EXL3_PANEL_ROWS=${VYBFORGE_BENCH_ORACLE_EXL3_PANEL_ROWS:-4}
[[ $VYBFORGE_DEVICE_EXL3_PANEL_ROWS == 4 ||
    ( $VYBFORGE_DEVICE_EXL3_PANEL_ROWS == 8 && $VYBFORGE_DEVICE_EXL3_PANEL_THREADS == 128 ) ]]
export VYBFORGE_DEVICE_SPEC_MODE=lookup-sixteen VYBFORGE_DEVICE_HTTP=0 VYBFORGE_DEVICE_ORACLE_IDS="$line"
base=${VYBFORGE_BENCH_ARTIFACT_ROOT:-$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201}
out="$base/$tag"
if [[ ${VYBFORGE_BENCH_ORACLE_NUMERIC_GATE:-0} == 1 ]]; then
    gate="$base/$tag-gate"
    VYBFORGE_DEVICE_GATE_ROWS=16 VYBFORGE_DEVICE_GATE_TREE=0 VYBFORGE_DEVICE_GATE_ACTIVE_PREFIX=1 \
        VYBFORGE_DEVICE_GATE_ROLLBACK=1 bash scripts/device_gate_pair.sh "$tag-gate" "$gate"
    (cd "$gate" && sha256sum -c "$repo/doc/benchmarks/2026-12-03-spark-target-layout/target-gate/numeric.sha256") |
        tee "$gate/numeric-check.log"
fi
VYBFORGE_DEVICE_ARTIFACTS="$out" bash scripts/device_pair.sh "$workload" 160 "$tag"
for rank in 0 1; do
    grep -q "^GLM_DEVICE_ORACLE_DIAGNOSTIC rank=$rank rows=16$" "$out/rank$rank.log"
    grep -q "^GLM_DEVICE_GENERATE_DONE rank=$rank emitted=160" "$out/rank$rank.log"
done
VYBFORGE_BENCH_MODE=oracle VYBFORGE_BENCH_CLI_TOKENS=160 \
    VYBFORGE_BENCH_FROM_NATIVE_LOG="$out/rank0.log" VYBFORGE_BENCH_TRACE="$out/oracle.json" \
    "${bench[@]}" | tee "$out/oracle-timing.log"
VYBFORGE_BENCH_PARITY_CANDIDATE_MODE=oracle VYBFORGE_BENCH_PARITY_GREEDY="$greedy" \
    VYBFORGE_BENCH_PARITY_SPECULATIVE="$out/oracle.json" "${bench[@]}" | tee "$out/parity.log"
