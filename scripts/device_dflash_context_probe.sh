#!/usr/bin/env bash
set -euo pipefail
if [[ ($# != 3 && $# != 4) || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN DFLASH_SAFETENSORS_OR_DASH ARTIFACT_DIRECTORY [LAYER_FIXTURE]\n' "$0" >&2
    exit 2
fi
run=$1
checkpoint=$2
out=$(realpath -m "$3")
fixture=${4:-}
cd "$(git -C "$(dirname "$(realpath "$0")")" rev-parse --show-toplevel)"
expected_checkpoint=8931dc522be0aa31760a7463f8d2f8044fa3e6d40be2e87aa08e9fd17bfd6683
test_kind=block
marker=GLM_DFLASH_BLOCK_OK
if [[ $checkpoint != - ]]; then
    checkpoint=$(realpath "$checkpoint")
    actual=$(sha256sum "$checkpoint")
    [[ ${actual%% *} == "$expected_checkpoint" ]] || exit 2
    test_kind=context
    marker=GLM_DFLASH_CONTEXT_OK
fi

if [[ -n $fixture ]]; then
    [[ $test_kind == context ]] || exit 2
    fixture=$(realpath "$fixture")
    [[ $(stat -c %s "$fixture") == 655360 ]] || exit 2
    test_kind=layer
    marker=GLM_DFLASH_LAYER_OK
fi
mlp_shards=${VYBFORGE_DFLASH2_MLP_SHARDS:-0}
case "$mlp_shards:$test_kind" in
    0:*) ;;
    1:layer) marker=GLM_DFLASH_LAYER_TP_EXACT ;;
    *) exit 2 ;;
esac
mkdir "$out"
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"
stage="/tmp/vybforge-dflash-$test_kind-$run"
toolchain=${TP_VYB_DIR:-/srv/models/vybforge/toolchains/vyb-d78b0f69}
expected_toolchain=${TP_VYB_SHA256:-6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f}
nodes=("${TP_LEFTY:-lefty.tail62b3b3.ts.net}" "${TP_RIGHTY:-righty.tail62b3b3.ts.net}")
ptx=(native/build/glm_dflash_block.ptx)
if [[ $checkpoint != - ]]; then
    ptx=(native/build/{glm_bf16_row,lm_head,layer}.ptx)
    printf '%s  %s\n' "$expected_checkpoint" model.safetensors >"$out/checkpoint.sha256"
fi
if [[ $test_kind == layer ]]; then
    ptx+=(native/build/{glm_dflash_block,glm_shared_ffn}.ptx)
    sha256sum "$fixture" >"$out/fixture.sha256"
fi
bundle=$(mktemp "/tmp/vybforge-dflash-$test_kind-$run.XXXXXXXX.tar")
test_source="native/host/test_glm_dflash_$test_kind.vyb"
tar -cf "$bundle" native/{tensor,glm53,torchload,json}/*.vyb "$test_source" "${ptx[@]}"
sha256sum "$bundle" "${ptx[@]}" >"$out/input.sha256"
exec 8>/tmp/vybforge_tppair.lock
flock -w "${TP_DEVICE_LOCK_WAIT:-7200}" 8
pids=()
for rank in 0 1; do
    node=${nodes[rank]}
    actual=$(ssh -o ConnectTimeout=5 "$node" "sha256sum $toolchain/build/vyb")
    [[ ${actual%% *} == "$expected_toolchain" ]] || exit 3
    ssh -o ConnectTimeout=5 "$node" "mkdir $stage"
    scp -q "$bundle" "$node:$stage/input.tar"
    if [[ $checkpoint != - ]]; then
        remote_checkpoint=${TP_DFLASH_REMOTE_CHECKPOINT:-}
        if [[ -n $remote_checkpoint ]]; then
            [[ $remote_checkpoint =~ ^/[A-Za-z0-9_./-]+$ ]] || exit 2
            ssh -o ConnectTimeout=5 "$node" "ln -s $remote_checkpoint $stage/model.safetensors"
        else
            scp -q "$checkpoint" "$node:$stage/model.safetensors"
        fi
        ssh -o ConnectTimeout=5 "$node" "cd $stage && printf '%s  %s\n' $expected_checkpoint model.safetensors | sha256sum --check"
    fi
    if [[ -n $fixture ]]; then
        scp -q "$fixture" "$node:$stage/layer.fixture"
    fi
    ssh -o ConnectTimeout=5 "$node" "cd $stage && tar -xf input.tar"
done
probe_program=(
    "$toolchain/build/vyb"
    --module-path native/glm53
    --module-path native/tensor
    --module-path native/torchload
    --module-path native/json
    --module-path "$toolchain/stdlib/network"
    --module-path "$toolchain/bindings/cuda"
    "$test_source"
)
printf -v remote_stage '%q' "$stage"
for rank in 0 1; do
    printf -v launch '%q ' timeout -k 15s 240s env \
        "VYB_STDLIB=$toolchain/stdlib" \
        "VYBFORGE_DFLASH2_CHECKPOINT=$stage/model.safetensors" \
        "VYBFORGE_DFLASH2_FIXTURE=$stage/layer.fixture" \
        "VYBFORGE_DFLASH2_MLP_SHARDS=$mlp_shards" \
        "NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0" "NCCL_SOCKET_IFNAME=enp1s0f0np0" \
        "PORT=${TP_DEVICE_PORT:-18578}" "PEER_IP=${TP_LEFTY_PEER_IP:-192.168.192.1}" \
        "RANK=$rank" "${probe_program[@]}"
    ssh -o ConnectTimeout=5 "${nodes[rank]}" "cd $remote_stage && $launch" \
        >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
    if [[ $mlp_shards == 1 && $rank == 0 ]]; then sleep 4; fi
done
rc=0
for rank in 0 1; do
    wait "${pids[rank]}" || rc=1
    grep -q "^$marker rank=$rank " "$out/rank$rank.log" || rc=1
done
cat "$out"/rank{0,1}.log
exit "$rc"
