#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN_TAG\n' "$0" >&2
    exit 2
fi
tag=$1
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
out=$(realpath -m "${VYBFORGE_BENCH_ARTIFACT_ROOT:-$repo/artifacts/tp2}/$tag")
mkdir -p "$(dirname "$out")"
mkdir "$out"
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"

weights=/tmp/vybforge-dfly2-07c46b4b
model=${VYBFORGE_DFLY2_GGUF:-$weights/model.gguf}
expected=996cd15615e832e1bd2aa647e10c3369851a5b9d45bb6916904d7e8829686673
actual=$(sha256sum "$model")
[[ ${actual%% *} == "$expected" ]]
printf '%s  model.gguf\n' "$expected" >"$out/checkpoint.sha256"

bundle=$(mktemp /tmp/vybforge-dfly2-upload.XXXXXXXX.tar)
driver=native/host/test_glm_dfly2_load.vyb
sources=(
    "$driver"
    native/gguf/gguf_index.vyb
    native/glm53/glm_device_dfly2_load.vyb
    native/tensor/*.vyb
    native/torchload/*.vyb
    native/json/*.vyb
)
batch=${VYBFORGE_DFLY2_PROJECT_BATCH:-0}
proof=GLM_DFLY2_UPLOAD_OK
details='tensors=93 '
if [[ ${VYBFORGE_DFLY2_PROJECT_PROBE:-0} == 1 ]]; then
    compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
    expected_compiler=0f544e9efaaa5cc16b860e1d57ad95ac566764f4c344a4ed2775fa59911273bb
    actual=$(sha256sum "$compiler")
    [[ ${actual%% *} == "$expected_compiler" ]]
    driver=native/host/test_glm_dfly2_project.vyb
    sources[0]=$driver
    sources+=(native/host/dfly2_attention_probe.vyb native/host/dfly2_moe_probe.vyb
        native/host/dfly2_quant_probe.vyb native/host/dfly2_trunk_probe.vyb native/host/dfly2_edges_probe.vyb
        native/glm53/glm_device_dfly2_layer.vyb native/glm53/glm_device_dfly2_moe.vyb native/glm53/glm_device_dfly2_edges.vyb
        native/glm53/glm_device_collective.vyb native/glm53/glm_device_rank.vyb)
    mkdir -p native/build
    source=native/kernels/rq4k.vyb
    ptx=native/build/rq4k.ptx
    details='values=3072$'
    if [[ $batch == 1 ]]; then
        source=native/kernels/glm_dfly2_attention.vyb
        ptx=native/build/glm_dfly2_attention.ptx
        details='values=27648$'
        VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib "$compiler" --kernel native/kernels/rq4k.vyb --ptx native/build/rq4k.ptx
        VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib "$compiler" --kernel native/kernels/glm_dfly2_moe.vyb --ptx native/build/glm_dfly2_moe.ptx
        VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib "$compiler" --kernel native/kernels/glm_dfly2_hc.vyb --ptx native/build/glm_dfly2_hc.ptx
        sources+=(native/build/rq4k.ptx native/build/glm_dfly2_moe.ptx native/build/glm_dfly2_hc.ptx)
    fi
    VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib "$compiler" --kernel "$source" --ptx "$ptx"
    sources+=(native/glm53/glm_device_dfly2_projection.vyb "$ptx")
    proof=GLM_DFLY2_PROJECTION_OK
fi
tar -cf "$bundle" "${sources[@]}"
sha256sum "$bundle" "$driver" >"$out/input.sha256"

exec 9>/tmp/vybforge_tppair.lock
flock -w 7200 9
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
stage=/tmp/vybforge-$tag
toolchain=/srv/models/vybforge/toolchains/vyb-d78b0f69
compiler_sha=6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f
pids=()
for rank in 0 1; do
    node=${nodes[$rank]}
    actual=$(ssh -x "$node" "sha256sum $toolchain/build/vyb")
    [[ ${actual%% *} == "$compiler_sha" ]]
    ssh -x "$node" "mkdir -p $weights; mkdir $stage"
    if ! ssh -x "$node" "test -f $weights/model.gguf"; then
        partial=$(ssh -x "$node" "mktemp $weights/gguf.XXXXXXXX")
        scp -q "$model" "$node:$partial"
        ssh -x "$node" "printf '%s  %s\n' $expected $partial | sha256sum --check && mv $partial $weights/model.gguf"
    fi
    ssh -x "$node" "printf '%s  %s\n' $expected $weights/model.gguf | sha256sum --check"
    scp -q "$bundle" "$node:$stage/input.tar"
done
for rank in 0 1; do
    node=${nodes[$rank]}
    launch=(timeout -k 15s 300s env "RANK=$rank" "VYBFORGE_DFLY2_GGUF=$weights/model.gguf"
        "VYBFORGE_DFLY2_PROJECT_BATCH=$batch"
        "PEER_IP=${TP_LEFTY_PEER_IP:-192.168.192.1}" "PORT=${TP_DEVICE_PORT:-18479}"
        "NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0" "NCCL_SOCKET_IFNAME=enp1s0f0np0"
        "VYB_STDLIB=$toolchain/stdlib" "$toolchain/build/vyb"
        --module-path native/gguf --module-path native/glm53 --module-path native/tensor
        --module-path native/torchload --module-path native/json
        --module-path "$toolchain/bindings/cuda" --module-path "$toolchain/stdlib/network" "$driver")
    printf -v command '%q ' "${launch[@]}"
    ssh -x "$node" "cd $stage && tar -xf input.tar && $command" >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
done
failed=0
for rank in 0 1; do
    wait "${pids[$rank]}" || failed=1
    grep -q "^$proof rank=$rank $details" "$out/rank$rank.log" || failed=1
    if [[ $proof == GLM_DFLY2_PROJECTION_OK && $batch == 1 ]]; then
        grep -qx "GLM_DFLY2_QUERY_OK rank=$rank checked_values=36" "$out/rank$rank.log" || failed=1
        grep -qx "GLM_DFLY2_Q8_OK rank=$rank checked_values=3072" "$out/rank$rank.log" || failed=1
        grep -qx "GLM_DFLY2_MIX_OK rank=$rank checked_values=108" "$out/rank$rank.log" || failed=1
        grep -qx "GLM_DFLY2_ATTENTION_OK rank=$rank values=24576 rows=6" "$out/rank$rank.log" || failed=1
        grep -qx "GLM_DFLY2_ROUTER_OK rank=$rank selections=36" "$out/rank$rank.log" || failed=1
        grep -qx "GLM_DFLY2_EXPERT_OK rank=$rank values=24" "$out/rank$rank.log" || failed=1
        grep -qx "GLM_DFLY2_EXPERT_REDUCE_OK rank=$rank values=24" "$out/rank$rank.log" || failed=1
        grep -q "^GLM_DFLY2_TRUNK_OK rank=$rank layers=3 rows=6 digest=" "$out/rank$rank.log" || failed=1
        grep -qx "GLM_DFLY2_EDGES_OK rank=$rank rows=6" "$out/rank$rank.log" || failed=1
    fi
done
if [[ $proof == GLM_DFLY2_PROJECTION_OK && $batch == 1 && $failed == 0 ]]; then
    for rank in 0 1; do
        sed -n 's/^GLM_DFLY2_TRUNK_OK .* digest=//p' "$out/rank$rank.log" >"$out/rank$rank.trunk-digest"
    done
    cmp "$out/rank0.trunk-digest" "$out/rank1.trunk-digest" || failed=1
fi
cat "$out"/rank{0,1}.log
exit "$failed"
