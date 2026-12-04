#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf "Usage: %s RUN_TAG\n" "$0" >&2
    exit 2
fi
tag=$1
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
commit=6d2b1d4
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
    "VYBFORGE_DFLASH2_Q4_MLP=$draft_q4"
    "VYBFORGE_DEVICE_DSA_BATCH=$dsa_batch"
    "VYBFORGE_DEVICE_DSA_PANEL=$dsa_panel"
    VYBFORGE_DEVICE_DSA_OVERLAP=1
    VYBFORGE_DEVICE_KDA_OVERLAP=1
    VYBFORGE_DEVICE_STACK_REPLAY=0
)
if [[ -n ${SSH_AUTH_SOCK:-} ]]; then native+=("SSH_AUTH_SOCK=$SSH_AUTH_SOCK"); fi

for variant in bf16 q4; do
    packed=0
    if [[ $variant == q4 ]]; then packed=1; fi
    case_tag="$tag-$variant"
    "${native[@]}" VYBFORGE_DEVICE_SPEC_MODE=dflash VYBFORGE_DEVICE_MTP_VERIFY_GPU=1 VYBFORGE_DEVICE_NSYS=1 \
        "VYBFORGE_DFLASH2_VOCAB_Q4=$packed" "VYBFORGE_DFLASH2_CHECKPOINT=$draft" \
        "VYBFORGE_DEVICE_ARTIFACTS=$artifacts/$case_tag" bash scripts/device_pair.sh code 40 "$case_tag"
done
