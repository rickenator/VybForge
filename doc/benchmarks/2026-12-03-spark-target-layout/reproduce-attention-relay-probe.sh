#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN_TAG\n' "$0" >&2
    exit 2
fi
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
run=$1
out="$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201/$run"
stage="/tmp/vybforge-device-$run"
toolchain=/srv/models/vybforge/toolchains/vyb-d78b0f69
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
compiler_sha=0f544e9efaaa5cc16b860e1d57ad95ac566764f4c344a4ed2775fa59911273bb
runtime_sha=6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f
actual=$(sha256sum "$compiler")
[[ ${actual%% *} == "$compiler_sha" ]]
mkdir "$out"

scratch=$(mktemp -d)
trap 'rm -f "$scratch/layer.ptx" "$scratch/layer.cubin" "$scratch/input.tar"; rmdir "$scratch"' EXIT
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
"$compiler" --kernel native/kernels/layer.vyb --ptx "$scratch/layer.ptx"
tar -cf "$scratch/input.tar" native/{tensor,glm53,torchload,json}/*.vyb native/host/test_glm_attention_relay.vyb \
    -C "$scratch" layer.ptx
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"
(cd "$scratch" && sha256sum layer.ptx input.tar) >"$out/input.sha256"

exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
for rank in 0 1; do
    node=${nodes[$rank]}
    actual=$(ssh -o ConnectTimeout=5 "$node" "sha256sum $toolchain/build/vyb")
    [[ ${actual%% *} == "$runtime_sha" ]]
    ssh -o ConnectTimeout=5 "$node" "mkdir $stage"
    scp -q "$scratch/input.tar" "$node:$stage/input.tar"
done
pids=()
for rank in 0 1; do
    ssh -o ConnectTimeout=5 "${nodes[$rank]}" "cd $stage && tar -xf input.tar &&
        timeout -k 15s 240s env VYB_STDLIB=$toolchain/stdlib VYBFORGE_DEVICE_ATTN_RELAY=1 NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 NCCL_SOCKET_IFNAME=enp1s0f0np0 RANK=$rank \
        $toolchain/build/vyb --module-path native/glm53 --module-path native/tensor --module-path native/json \
        --module-path native/torchload --module-path $toolchain/bindings/cuda --module-path $toolchain/stdlib/network \
        native/host/test_glm_attention_relay.vyb" >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
    if [[ $rank == 0 ]]; then sleep 1; fi
done
rc=0
for rank in 0 1; do
    wait "${pids[$rank]}" || rc=1
    [[ $(grep -c "^ATTENTION_RELAY_EXACT rank=$rank " "$out/rank$rank.log") == 4 ]] || rc=1
done
cat "$out"/rank{0,1}.log
exit "$rc"
