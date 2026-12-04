#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN_TAG\n' "$0" >&2
    exit 2
fi
tag=$1
receipt=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$receipt" rev-parse --show-toplevel)
greedy="$repo/doc/benchmarks/2026-12-02-spark-paired-fixed-http"
commit=$(cat "$receipt/vocab-panel-exl-stream-gate/commit")
export VYB_STDLIB=$(realpath "${VYBFORGE_BENCH_BUILD_STDLIB:-/tmp/vybforge-vyb-arch-validation/stdlib}")
compiler=$(realpath "${VYBFORGE_BENCH_BUILD_VYB:-/tmp/vybforge-vyb-stream-bin/vyb}")
expected=cc216acca170b7ca0ea08fffd53b25127cf70777def81ee466f01f74744dbaed
actual=$(sha256sum "$compiler")
if [[ ${actual%% *} != "$expected" ]]; then
    printf 'Vyb compiler digest does not match %s\n' "$expected" >&2
    exit 2
fi
if ! git -C "$repo" cat-file -e "$commit^{commit}" 2>/dev/null; then
    git -C "$repo" fetch origin codex/spark-exl3-stream
fi
base=$(realpath -m "${VYBFORGE_BENCH_ARTIFACT_ROOT:-$repo/artifacts/tp2}")
root=$(mktemp -d /tmp/vybforge-integrated-frozen.XXXXXXXX)
git -C "$repo" worktree add --detach "$root" "$commit"
cd "$root"
make -j3 -f native/Makefile VYB="$compiler" glm53-ptx
export TP_DEVICE_LOCK_WAIT=7200 VYBFORGE_DEVICE_BF16_LAYOUT=coalesced
export VYBFORGE_DEVICE_EXL3_STAGE=paired-fused-reduce VYBFORGE_DEVICE_HC_BALANCE=parallel
export VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded VYBFORGE_DEVICE_DSA_LAYOUT=head-sharded
export VYBFORGE_DEVICE_KDA_BETA_STAGE=products VYBFORGE_DEVICE_KDA_ROTATE=1
export VYBFORGE_DEVICE_ROUTER_STAGE=1 VYBFORGE_DEVICE_ROUTER_WARPS=1
export VYBFORGE_DEVICE_LOAD_PIPELINE=1 VYBFORGE_DEVICE_SHARED_OVERLAP=1 VYBFORGE_DEVICE_FAST_PLAN=1 VYBFORGE_DEVICE_SHARED_SHARDS=1 VYBFORGE_DEVICE_HEAD_PACKED=1 VYBFORGE_DEVICE_KDA_PACKED=1 VYBFORGE_DEVICE_DSA_OVERLAP=1 VYBFORGE_DEVICE_KDA_OVERLAP=1 VYBFORGE_DEVICE_STACK_REPLAY=0 VYBFORGE_DEVICE_ROUTER_PRODUCTS=1
export VYBFORGE_DEVICE_EXL3_WARP_HADAMARD=1
export VYBFORGE_DFLASH2_CHECKPOINT=${VYBFORGE_BENCH_DRAFT_PATH:-/tmp/vybforge-dflash-context-dflash-context-v1/model.safetensors}
export VYBFORGE_DEVICE_KDA_RECOMPUTE=1
export VYBFORGE_DEVICE_FFN_K4=1 VYBFORGE_DEVICE_ATTN_K4=1
export VYBFORGE_DEVICE_DENSE_SHARDS=1 VYBFORGE_DEVICE_EXL3_WARP_LOAD=2
export VYBFORGE_DEVICE_KDA_BATCH_STATE=1 VYBFORGE_DEVICE_DSA_BATCH=1
export VYBFORGE_DEVICE_DSA_PANEL=1
gate="$base/$tag-gate"
VYBFORGE_DEVICE_GATE_TREE=1 VYBFORGE_DEVICE_GATE_ROWS=4 VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
    bash scripts/device_gate_pair.sh "$tag-gate" "$gate"
(cd "$gate" && sha256sum -c "$receipt/target-gate/numeric.sha256")
trial="$base/$tag-http"
export VYBFORGE_DEVICE_HTTP=1 VYBFORGE_DEVICE_SPEC_MODE=dflash VYBFORGE_DEVICE_MTP_VERIFY_GPU=1
export VYBFORGE_DEVICE_HEAD_PRECAST=1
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
        VYBFORGE_BENCH_PARITY_GREEDY="$greedy/$name.json" \
        VYBFORGE_BENCH_PARITY_SPECULATIVE="$trace" verify >"$trial/$name.layout-parity.log"
    grep -H '^BENCH_PARITY_OK' "$trial/$name.layout-parity.log"
done
VYBFORGE_BENCH_MODE=speculative VYBFORGE_BENCH_REPORT_DIR="$trial" verify | tee "$trial/release-report.log"
