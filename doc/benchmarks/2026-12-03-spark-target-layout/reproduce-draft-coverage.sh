#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf "Usage: %s RUN_TAG\n" "$0" >&2
    exit 2
fi
tag=$1
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
greedy="$repo/doc/benchmarks/2026-12-02-spark-paired-fixed-http"
[[ -z $(git -C "$repo" status --porcelain) ]]
commit=$(git -C "$repo" rev-parse HEAD)
dsa_batch=1
dsa_panel=1
head_precast=1
exl3_warp_load=2
hc_balance=warp
draft_q4=dot
artifacts=$(realpath -m "${VYBFORGE_BENCH_ARTIFACT_ROOT:-$repo/artifacts/tp2}")
draft=${VYBFORGE_BENCH_DRAFT_PATH:-/tmp/vybforge-dflash-context-dflash-context-v1/model.safetensors}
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
    "VYBFORGE_DEVICE_HEAD_PRECAST=$head_precast"
    "VYBFORGE_DEVICE_DSA_BATCH=$dsa_batch"
    "VYBFORGE_DEVICE_DSA_PANEL=$dsa_panel"
    VYBFORGE_DEVICE_DSA_OVERLAP=1
    VYBFORGE_DEVICE_KDA_OVERLAP=1
    VYBFORGE_DEVICE_STACK_REPLAY=0
)
if [[ -n ${SSH_AUTH_SOCK:-} ]]; then native+=("SSH_AUTH_SOCK=$SSH_AUTH_SOCK"); fi


benchmark=("$compiler" --module-path native/json --module-path native/tokenizer
    --module-path "$stdlib/network" native/host/glm_bench.vyb)
for engine in dflash mtp; do
    spec_mode=dflash
    q4_mlp=dot
    if [[ $engine == mtp ]]; then spec_mode=mtp-four; q4_mlp=0; fi
    for workload in code math; do
        case_tag="$tag-$engine-$workload"
        out="$artifacts/$case_tag"
        if ! grep -aq "^GLM_DEVICE_GENERATE_DONE rank=0 emitted=160$" "$out/rank0.log" 2>/dev/null ||
            ! grep -aq "^GLM_DEVICE_GENERATE_DONE rank=1 emitted=160$" "$out/rank1.log" 2>/dev/null; then
            "${native[@]}" "VYBFORGE_DEVICE_SPEC_MODE=$spec_mode" VYBFORGE_DEVICE_MTP_VERIFY_GPU=1 \
                VYBFORGE_DEVICE_DRAFT_COVERAGE=1 VYBFORGE_DFLASH2_VOCAB_Q4=1 VYBFORGE_DEVICE_MTP_PROPOSAL_Q4=1 \
                "VYBFORGE_DFLASH2_Q4_MLP=$q4_mlp" "VYBFORGE_DFLASH2_CHECKPOINT=$draft" \
                "VYBFORGE_DEVICE_ARTIFACTS=$out" bash scripts/device_pair.sh "$workload" 160 "$case_tag"
        fi
        for rank in 0 1; do
            grep -aq "^GLM_DEVICE_GENERATE_DONE rank=$rank emitted=160$" "$out/rank$rank.log"
        done
        [[ $(grep -ac "^GLM_DEVICE_DRAFT_COVERAGE mode=$engine " "$out/rank0.log") == 159 ]]
        env VYBFORGE_BENCH_MODE=speculative "VYBFORGE_BENCH_WORKLOAD=$workload" \
            "VYBFORGE_BENCH_FROM_NATIVE_LOG=$out/rank0.log" "VYBFORGE_BENCH_TRACE=$out/tokens.json" \
            "${benchmark[@]}" >"$out/diagnostic-replay.log"
        env "VYBFORGE_BENCH_WORKLOAD=$workload" VYBFORGE_BENCH_PARITY_CANDIDATE_MODE=speculative \
            "VYBFORGE_BENCH_PARITY_GREEDY=$greedy/$workload-1.json" \
            "VYBFORGE_BENCH_PARITY_SPECULATIVE=$out/tokens.json" \
            "${benchmark[@]}" | tee "$out/parity.log"
        grep -aq "^BENCH_PARITY_OK workload=$workload tokens=160$" "$out/parity.log"
    done
done
