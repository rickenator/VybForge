#!/usr/bin/env bash
# Compare replicated and two-rank head-sharded checkpoint KDA.
set -euo pipefail
if [[ $# != 4 || ! $1 =~ ^[14]$ || ! $2 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf "Usage: %s {1|4} RUN FIXTURE_DIRECTORY ARTIFACT_DIRECTORY\n" "$0" >&2
    exit 2
fi
rows=$1
run=$2
fixture=$(realpath "$3")
out=$(realpath -m "$4")
for name in start.bin row0.bin row1.bin; do
    [[ -s $fixture/$name ]] || exit 2
done
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
mkdir -p "$(dirname "$out")"
mkdir "$out"
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"
stage="/tmp/vybforge-kda-shard-$run"
toolchain=${TP_VYB_DIR:-/srv/models/vybforge/toolchains/vyb-d78b0f69}
expected=${TP_VYB_SHA256:-6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f}
nodes=("${TP_LEFTY:-lefty.tail62b3b3.ts.net}" "${TP_RIGHTY:-righty.tail62b3b3.ts.net}")
port=${TP_DEVICE_PORT:-18527}
peer=${TP_LEFTY_PEER_IP:-192.168.192.1}
ptx=(native/build/{glm_bf16_row,layer,kda_decode}.ptx)
bundle=$(mktemp "/tmp/vybforge-kda-shard-$run.XXXXXXXX.tar")
tar -cf "$bundle" native/{tensor,glm53,torchload,json}/*.vyb native/host/test_glm_device_kda_shard.vyb "${ptx[@]}" \
    -C "$fixture" start.bin row0.bin row1.bin
sha256sum "$bundle" "$fixture"/{start,row0,row1}.bin "${ptx[@]}" >"$out/input.sha256"
exec 8>/tmp/vybforge_tppair.lock
flock -w "${TP_DEVICE_LOCK_WAIT:-7200}" 8
pids=()
for rank in 0 1; do
    node=${nodes[rank]}
    actual=$(ssh -o ConnectTimeout=5 "$node" "sha256sum $toolchain/build/vyb")
    [[ ${actual%% *} == "$expected" ]] || exit 3
    ssh -o ConnectTimeout=5 "$node" "mkdir $stage"
    scp -q "$bundle" "$node:$stage/input.tar"
    ssh -o ConnectTimeout=5 "$node" "cd $stage && tar -xf input.tar"
done
for rank in 0 1; do
    ssh -o ConnectTimeout=5 "${nodes[rank]}" \
        "cd $stage && timeout -k 15s 240s env VYB_STDLIB=$toolchain/stdlib VYBFORGE_KDA_FIXTURE=$stage VYBFORGE_KDA_SHARD_ROWS=$rows RANK=$rank PORT=$port PEER_IP=$peer NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 NCCL_SOCKET_IFNAME=enp1s0f0np0 $toolchain/build/vyb --module-path native/glm53 --module-path native/tensor --module-path native/json --module-path native/torchload --module-path $toolchain/stdlib/network --module-path $toolchain/bindings/cuda native/host/test_glm_device_kda_shard.vyb" \
        >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
    if [[ $rank == 0 ]]; then sleep 4; fi
done
rc=0
for rank in 0 1; do
    wait "${pids[rank]}" || rc=1
    grep -q "^GLM_KDA_SHARD_EXACT rank=$rank " "$out/rank$rank.log" || rc=1
done
cat "$out"/rank{0,1}.log
exit "$rc"
