#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN DFLASH_SAFETENSORS ARTIFACT_DIRECTORY\n' "$0" >&2
    exit 2
fi
run=$1
checkpoint=$(realpath "$2")
out=$(realpath -m "$3")
cd "$(git -C "$(dirname "$(realpath "$0")")" rev-parse --show-toplevel)"
expected_checkpoint=8931dc522be0aa31760a7463f8d2f8044fa3e6d40be2e87aa08e9fd17bfd6683
actual=$(sha256sum "$checkpoint")
[[ ${actual%% *} == "$expected_checkpoint" ]] || exit 2

mkdir "$out"
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"
stage="/tmp/vybforge-dflash-context-$run"
toolchain=${TP_VYB_DIR:-/srv/models/vybforge/toolchains/vyb-d78b0f69}
expected_toolchain=${TP_VYB_SHA256:-6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f}
nodes=("${TP_LEFTY:-lefty.tail62b3b3.ts.net}" "${TP_RIGHTY:-righty.tail62b3b3.ts.net}")
ptx=(native/build/{glm_bf16_row,lm_head,layer}.ptx)
bundle=$(mktemp "/tmp/vybforge-dflash-context-$run.XXXXXXXX.tar")
tar -cf "$bundle" native/{tensor,glm53,torchload,json}/*.vyb native/host/test_glm_dflash_context.vyb "${ptx[@]}"
printf '%s  %s\n' "$expected_checkpoint" model.safetensors >"$out/checkpoint.sha256"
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
    scp -q "$checkpoint" "$node:$stage/model.safetensors"
    ssh -o ConnectTimeout=5 "$node" "cd $stage && tar -xf input.tar && printf '%s  %s\n' $expected_checkpoint model.safetensors | sha256sum --check"
done
for rank in 0 1; do
    ssh -o ConnectTimeout=5 "${nodes[rank]}"         "cd $stage && timeout -k 15s 240s env VYB_STDLIB=$toolchain/stdlib VYBFORGE_DFLASH2_CHECKPOINT=$stage/model.safetensors RANK=$rank $toolchain/build/vyb --module-path native/glm53 --module-path native/tensor --module-path native/torchload --module-path native/json --module-path $toolchain/stdlib/network --module-path $toolchain/bindings/cuda native/host/test_glm_dflash_context.vyb"         >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
done
rc=0
for rank in 0 1; do
    wait "${pids[rank]}" || rc=1
    grep -q "^GLM_DFLASH_CONTEXT_OK rank=$rank " "$out/rank$rank.log" || rc=1
done
cat "$out"/rank{0,1}.log
exit "$rc"
