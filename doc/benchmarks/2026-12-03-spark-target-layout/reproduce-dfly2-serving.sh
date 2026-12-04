#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN_TAG [dfly2|dfly2-four]\n' "$0" >&2
    exit 2
fi
tag=$1
mode=${2:-dfly2}
case "$mode" in dfly2|dfly2-four) ;; *) exit 2 ;; esac
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
artifacts=$(realpath -m "${VYBFORGE_BENCH_ARTIFACT_ROOT:-$repo/artifacts/tp2}")
compiler=$(realpath "${VYBFORGE_BENCH_BUILD_VYB:-/tmp/vyb-multiline-borrow/build/vyb-short-circuit}")
stdlib=$(realpath "${VYBFORGE_BENCH_BUILD_STDLIB:-/tmp/vyb-multiline-borrow/stdlib}")
compiler_sha=0f544e9efaaa5cc16b860e1d57ad95ac566764f4c344a4ed2775fa59911273bb
actual=$(sha256sum "$compiler")
if [[ ${actual%% *} != "$compiler_sha" ]]; then
    printf 'Godzilla Vyb compiler digest does not match %s\n' "$compiler_sha" >&2
    exit 2
fi


draft=${VYBFORGE_DFLY2_GGUF:-/tmp/vybforge-dfly2-07c46b4b/model.gguf}
cd "$repo"
export VYB_STDLIB="$stdlib"
make -j3 -f native/Makefile VYB="$compiler" glm53-ptx
for module in glm_dfly2_attention glm_dfly2_moe glm_dfly2_hc glm_dfly2_correction; do
    "$compiler" --kernel "native/kernels/$module.vyb" --ptx "native/build/$module.ptx"
done

native=(
    env -i "HOME=$HOME" "PATH=$PATH" "VYB_STDLIB=$stdlib"
    TP_DEVICE_LOCK_WAIT=7200
    VYBFORGE_DEVICE_BF16_LAYOUT=coalesced
    VYBFORGE_DEVICE_EXL3_STAGE=paired-fused-reduce
    VYBFORGE_DEVICE_EXL3_WARP_HADAMARD=1
    VYBFORGE_DEVICE_EXL3_WARP_LOAD=2
    VYBFORGE_DEVICE_DENSE_SHARDS=1
    VYBFORGE_DEVICE_FFN_K4=1
    VYBFORGE_DEVICE_ATTN_K4=1
    VYBFORGE_DEVICE_HC_BALANCE=warp
    VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded
    VYBFORGE_DEVICE_DSA_LAYOUT=head-sharded
    VYBFORGE_DEVICE_KDA_BETA_STAGE=products
    VYBFORGE_DEVICE_KDA_ROTATE=1
    VYBFORGE_DEVICE_KDA_RECOMPUTE=1
    VYBFORGE_DEVICE_KDA_BATCH_STATE=1
    VYBFORGE_DEVICE_KDA_PACKED=1
    VYBFORGE_DEVICE_ROUTER_STAGE=1
    VYBFORGE_DEVICE_ROUTER_WARPS=1
    VYBFORGE_DEVICE_ROUTER_PRODUCTS=1
    VYBFORGE_DEVICE_LOAD_PIPELINE=1
    VYBFORGE_DEVICE_FAST_PLAN=1
    VYBFORGE_DEVICE_SHARED_OVERLAP=1
    VYBFORGE_DEVICE_SHARED_SHARDS=1
    VYBFORGE_DEVICE_HEAD_PACKED=1
    VYBFORGE_DEVICE_DSA_BATCH=1
    VYBFORGE_DEVICE_DSA_DONATE=1
    "VYBFORGE_DFLY2_GGUF=$draft"
    "VYBFORGE_DFLY2_PROPOSAL_HEAD=${VYBFORGE_DFLY2_PROPOSAL_HEAD:-corrected}"
    VYBFORGE_DEVICE_DSA_PANEL=1
    VYBFORGE_DEVICE_DSA_OVERLAP=1
    VYBFORGE_DEVICE_KDA_OVERLAP=1
    VYBFORGE_DEVICE_STACK_REPLAY=0
)
if [[ -n ${SSH_AUTH_SOCK:-} ]]; then native+=("SSH_AUTH_SOCK=$SSH_AUTH_SOCK"); fi

trial="$artifacts/$tag"
"${native[@]}" VYBFORGE_DEVICE_HTTP=1 "VYBFORGE_DEVICE_SPEC_MODE=$mode" VYBFORGE_DEVICE_MTP_VERIFY_GPU=1 \
    "VYBFORGE_DEVICE_ARTIFACTS=$trial" bash scripts/device_pair.sh code 160 "$tag"

greedy="$repo/doc/benchmarks/2026-12-02-spark-paired-fixed-http"
verify=("$compiler" --module-path native/json --module-path native/tokenizer \
    --module-path "$stdlib/network" native/host/glm_bench.vyb)
for name in code-1 code-2 code-3 math-1 math-2 math-3 code-context-1 math-context-1; do
    VYBFORGE_BENCH_WORKLOAD="${name%-*}" VYBFORGE_BENCH_PARITY_CANDIDATE_MODE=speculative \
        VYBFORGE_BENCH_PARITY_GREEDY="$greedy/$name.json" \
        VYBFORGE_BENCH_PARITY_SPECULATIVE="$trial/$name.json" \
        "${verify[@]}" | tee "$trial/$name.layout-parity.log"
    grep -q '^BENCH_PARITY_OK ' "$trial/$name.layout-parity.log"
done
VYBFORGE_BENCH_MODE=speculative VYBFORGE_BENCH_REPORT_DIR="$trial" \
    "${verify[@]}" | tee "$trial/release-report.log"
