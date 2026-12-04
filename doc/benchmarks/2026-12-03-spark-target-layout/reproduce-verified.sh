#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN_TAG [vocab-panel-exl-pipeline-hc-dot4a|vocab-panel-exl-pipeline-hc-warp|vocab-panel-exl-pipeline|vocab-panel-hc-dot4a|vocab-panel-hc-warp|vocab-panel|vocab-panel-q4|vocab-precast|dsa-panel|dsa-batch|kda-dense-warp]\n' "$0" >&2
    exit 2
fi
tag=$1
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
receipt="$repo/doc/benchmarks/2026-12-03-spark-target-layout"
greedy="$repo/doc/benchmarks/2026-12-02-spark-paired-fixed-http"
variant=${2:-kda-dense-warp}
dsa_panel=0
head_precast=0
draft_q4=0
hc_balance=parallel
exl3_warp_load=1
case "$variant" in
    kda-dense-warp) dsa_batch=0 ;;
    dsa-batch) dsa_batch=1 ;;
    dsa-panel) dsa_batch=1; dsa_panel=1 ;;
    vocab-precast) dsa_batch=1; head_precast=1 ;;
    vocab-panel-exl-pipeline-hc-dot4a)
        dsa_batch=1
        dsa_panel=1
        head_precast=1
        exl3_warp_load=2
        hc_balance=warp
        draft_q4=dot
        ;;
    vocab-panel-exl-pipeline-hc-warp)
        dsa_batch=1
        dsa_panel=1
        head_precast=1
        exl3_warp_load=2
        hc_balance=warp
        ;;
    vocab-panel-exl-pipeline) dsa_batch=1; dsa_panel=1; head_precast=1; exl3_warp_load=2 ;;
    vocab-panel-hc-dot4a) dsa_batch=1; dsa_panel=1; head_precast=1; hc_balance=warp; draft_q4=dot ;;
    vocab-panel-hc-warp) dsa_batch=1; dsa_panel=1; head_precast=1; hc_balance=warp ;;
    vocab-panel) dsa_batch=1; dsa_panel=1; head_precast=1 ;;
    vocab-panel-q4) dsa_batch=1; dsa_panel=1; head_precast=1; draft_q4=1 ;;
    *) printf 'Unknown verification variant %s\n' "$variant" >&2; exit 2 ;;
esac
commit=$(cat "$receipt/$variant-http/commit")
draft_vocab_q4=${VYBFORGE_BENCH_DFLASH_VOCAB_Q4:-0}
draft_q4_query_output=${VYBFORGE_BENCH_DFLASH_Q4_QUERY_OUTPUT:-0}
hc_prefetch=${VYBFORGE_BENCH_HC_PREFETCH:-0}
hc_defer_norm=${VYBFORGE_BENCH_HC_DEFER_NORM:-0}
target_k8=${VYBFORGE_BENCH_TARGET_K8:-0}
rows=${VYBFORGE_BENCH_DFLASH_ROWS:-4}
adaptive=${VYBFORGE_BENCH_DFLASH_ADAPTIVE:-0}
gate_mixed=0
case "$rows:$target_k8:$adaptive" in
    4:0:0|4:1:0) spec_mode=dflash; gate_tree=1 ;;
    4:1:1) spec_mode=dflash-adaptive; gate_tree=0; gate_mixed=1 ;;
    8:0:0|8:1:0) spec_mode=dflash-wide; gate_tree=0 ;;
    8:0:1|8:1:1) spec_mode=dflash-adaptive-wide; gate_tree=0 ;;
    *) exit 2 ;;
esac
case "$draft_vocab_q4" in
    0) ;;
    1)
        [[ $variant == vocab-panel-exl-pipeline-hc-dot4a ]]
        [[ -z $(git -C "$repo" status --porcelain) ]]
        commit=$(git -C "$repo" rev-parse HEAD)
        ;;
    *) exit 2 ;;
esac
artifacts=$(realpath -m "${VYBFORGE_BENCH_ARTIFACT_ROOT:-$repo/artifacts/tp2}")
draft=${VYBFORGE_BENCH_DRAFT_PATH:-/tmp/vybforge-dflash-context-dflash-context-v1/model.safetensors}
draft_revision=${VYBFORGE_BENCH_DRAFT_REVISION:-7d74cdd881ed7e32c31175984a67823127b66cfe}
if [[ $draft_revision == 2c0a63b99802d00a2f2786adb809b5e5abb47567 ]]; then
    [[ $spec_mode == dflash-adaptive && $variant == vocab-panel-exl-pipeline-hc-dot4a && $draft_q4_query_output == 0 ]]
    [[ -z $(git -C "$repo" status --porcelain) ]]
    commit=$(git -C "$repo" rev-parse HEAD)
    draft=${VYBFORGE_BENCH_DRAFT_PATH:-/tmp/vybforge-dspine2-2c0a63b/model.safetensors}
    draft_q4=0
fi
compiler=$(realpath "${VYBFORGE_BENCH_BUILD_VYB:-/tmp/vyb-multiline-borrow/build/vyb-short-circuit}")
stdlib=$(realpath "${VYBFORGE_BENCH_BUILD_STDLIB:-/tmp/vyb-multiline-borrow/stdlib}")
compiler_sha=0f544e9efaaa5cc16b860e1d57ad95ac566764f4c344a4ed2775fa59911273bb
actual=$(sha256sum "$compiler")
if [[ ${actual%% *} != "$compiler_sha" ]]; then
    printf 'Godzilla Vyb compiler digest does not match %s\n' "$compiler_sha" >&2
    exit 2
fi

root=$(mktemp -d /tmp/vybforge-verified.XXXXXXXX)
git -C "$repo" worktree add --detach "$root" "$commit"
cd "$root"
export VYB_STDLIB="$stdlib"
kernels=(glm53-ptx)
if [[ $draft_q4 != 0 ]]; then kernels+=(glm53-draft-q4-ptx); fi
if [[ $draft_revision == 2c0a63b99802d00a2f2786adb809b5e5abb47567 ]]; then kernels+=(glm53-dspine-ptx); fi
if [[ $draft_revision == dae6d319510889a7f1ac5242d5b7fb2d5d95eb05 ]]; then kernels+=(glm53-dflash-long-ptx); fi
make -j3 -f native/Makefile VYB="$compiler" "${kernels[@]}"

native=(
    env -i "HOME=$HOME" "PATH=$PATH" "VYB_STDLIB=$stdlib"
    TP_DEVICE_LOCK_WAIT=7200
    VYBFORGE_DEVICE_BF16_LAYOUT=coalesced
    VYBFORGE_DEVICE_EXL3_STAGE=paired-fused-reduce
    VYBFORGE_DEVICE_EXL3_WARP_HADAMARD=1
    "VYBFORGE_DEVICE_EXL3_WARP_LOAD=$exl3_warp_load"
    VYBFORGE_DEVICE_DENSE_SHARDS=1
    VYBFORGE_DEVICE_FFN_K4=1
    VYBFORGE_DEVICE_ATTN_K4=1
    "VYBFORGE_DEVICE_HC_BALANCE=$hc_balance"
    "VYBFORGE_DEVICE_HC_PREFETCH=$hc_prefetch"
    "VYBFORGE_DEVICE_HC_DEFER_NORM=$hc_defer_norm"
    "VYBFORGE_DEVICE_TARGET_K8=$target_k8"
    VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded
    VYBFORGE_DEVICE_DSA_LAYOUT=head-sharded
    VYBFORGE_DEVICE_KDA_BETA_STAGE=products
    VYBFORGE_DEVICE_KDA_ROTATE=1
    VYBFORGE_DEVICE_KDA_RECOMPUTE=1
    VYBFORGE_DEVICE_KDA_BATCH_STATE=1
    "VYBFORGE_DEVICE_KDA_PHASED=${VYBFORGE_BENCH_KDA_PHASED:-0}"
    "VYBFORGE_DEVICE_KDA_PREPARE_BATCH=${VYBFORGE_BENCH_KDA_PREPARE_BATCH:-0}"
    VYBFORGE_DEVICE_KDA_PACKED=1
    VYBFORGE_DEVICE_ROUTER_STAGE=1
    "VYBFORGE_DEVICE_ROUTE_GROUP_PARALLEL=${VYBFORGE_BENCH_ROUTE_GROUP_PARALLEL:-0}"
    VYBFORGE_DEVICE_ROUTER_WARPS=1
    VYBFORGE_DEVICE_ROUTER_PRODUCTS=1
    VYBFORGE_DEVICE_LOAD_PIPELINE=1
    VYBFORGE_DEVICE_FAST_PLAN=1
    VYBFORGE_DEVICE_SHARED_OVERLAP=1
    VYBFORGE_DEVICE_SHARED_SHARDS=1
    VYBFORGE_DEVICE_HEAD_PACKED=1
    "VYBFORGE_DEVICE_HEAD_PRECAST=$head_precast"
    "VYBFORGE_DFLASH2_Q4_MLP=$draft_q4"
    "VYBFORGE_DFLASH2_Q4_QUERY_OUTPUT=$draft_q4_query_output"
    "VYBFORGE_DFLASH2_CONTEXT_OVERLAP=${VYBFORGE_BENCH_DFLASH_CONTEXT_OVERLAP:-0}"
    "VYBFORGE_DFLASH2_VOCAB_Q4=$draft_vocab_q4"
    "VYBFORGE_DEVICE_DSA_BATCH=$dsa_batch"
    "VYBFORGE_DEVICE_DSA_PANEL=$dsa_panel"
    VYBFORGE_DEVICE_DSA_OVERLAP=1
    VYBFORGE_DEVICE_KDA_OVERLAP=1
    VYBFORGE_DEVICE_STACK_REPLAY=0
)
if [[ -n ${SSH_AUTH_SOCK:-} ]]; then native+=("SSH_AUTH_SOCK=$SSH_AUTH_SOCK"); fi

gate="$artifacts/$tag-gate"
"${native[@]}" "VYBFORGE_DEVICE_GATE_ROWS=$rows" "VYBFORGE_DEVICE_GATE_TREE=$gate_tree" "VYBFORGE_DEVICE_GATE_MIXED=$gate_mixed" VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
    bash scripts/device_gate_pair.sh "$tag-gate" "$gate"
(cd "$gate" && sha256sum -c "$receipt/target-gate/numeric.sha256") | tee "$gate/numeric-check.log"

trial="$artifacts/$tag-http"
"${native[@]}" VYBFORGE_DEVICE_HTTP=1 "VYBFORGE_DEVICE_SPEC_MODE=$spec_mode" VYBFORGE_DEVICE_MTP_VERIFY_GPU=1 \
    "VYBFORGE_DFLASH2_CHECKPOINT=$draft" "VYBFORGE_DFLASH2_REVISION=$draft_revision" \
    "VYBFORGE_DEVICE_ARTIFACTS=$trial" \
    bash scripts/device_pair.sh code 160 "$tag-http"

verify=("$compiler" --module-path native/json --module-path native/tokenizer
    --module-path "$stdlib/network" native/host/glm_bench.vyb)
for name in code-1 code-2 code-3 math-1 math-2 math-3 code-context-1 math-context-1; do
    VYBFORGE_BENCH_WORKLOAD="${name%-*}" \
        VYBFORGE_BENCH_PARITY_CANDIDATE_MODE=speculative \
        VYBFORGE_BENCH_PARITY_GREEDY="$greedy/$name.json" \
        VYBFORGE_BENCH_PARITY_SPECULATIVE="$trial/$name.json" \
        "${verify[@]}" | tee "$trial/$name.parity.log"
    grep -q "^BENCH_PARITY_OK " "$trial/$name.parity.log"
done
VYBFORGE_BENCH_MODE=speculative VYBFORGE_BENCH_REPORT_DIR="$trial" \
    "${verify[@]}" | tee "$trial/release-report.log"
