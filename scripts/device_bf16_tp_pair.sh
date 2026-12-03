#!/usr/bin/env bash
# Compare one checkpoint BF16 matrix with a two-rank output-column split.
set -euo pipefail
if [[ $# != 4 || ! $1 =~ ^[14]$ || ! $2 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf "Usage: %s {1|4} RUN FIXTURE ARTIFACT_DIRECTORY\n" "$0" >&2
    exit 2
fi
rows=$1
run=$2
fixture=$(realpath "$3")
out=$(realpath -m "$4")
[[ -s $fixture ]] || exit 2
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
mkdir -p "$(dirname "$out")"
mkdir "$out"
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"
stage="/tmp/vybforge-bf16-tp-$run"
toolchain=${TP_VYB_DIR:-/srv/models/vybforge/toolchains/vyb-d78b0f69}
expected=${TP_VYB_SHA256:-6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f}
nodes=("${TP_LEFTY:-lefty.tail62b3b3.ts.net}" "${TP_RIGHTY:-righty.tail62b3b3.ts.net}")
port=${TP_DEVICE_PORT:-18526}
peer=${TP_LEFTY_PEER_IP:-192.168.192.1}
ptx=(native/build/{glm_bf16_row,layer}.ptx)
bundle=$(mktemp "/tmp/vybforge-bf16-tp-$run.XXXXXXXX.tar")
tar -cf "$bundle" native/{tensor,glm53,torchload,json}/*.vyb native/host/test_glm_device_bf16_tp.vyb "${ptx[@]}"
sha256sum "$bundle" "$fixture" "${ptx[@]}" >"$out/input.sha256"
exec 8>/tmp/vybforge_tppair.lock
flock -w "${TP_DEVICE_LOCK_WAIT:-7200}" 8
pids=()
for rank in 0 1; do
    node=${nodes[rank]}
    actual=$(ssh -o ConnectTimeout=5 "$node" "sha256sum $toolchain/build/vyb")
    [[ ${actual%% *} == "$expected" ]] || exit 3
    ssh -o ConnectTimeout=5 "$node" "mkdir $stage"
    scp -q "$bundle" "$node:$stage/input.tar"
    scp -q "$fixture" "$node:$stage/input.bin"
    ssh -o ConnectTimeout=5 "$node" "cd $stage && tar -xf input.tar"
done
for rank in 0 1; do
    ssh -o ConnectTimeout=5 "${nodes[rank]}" \
        "cd $stage && timeout -k 15s 240s env VYB_STDLIB=$toolchain/stdlib VYBFORGE_BF16_TP_FIXTURE=$stage/input.bin VYBFORGE_BF16_PROBE_ROWS=$rows RANK=$rank PORT=$port PEER_IP=$peer NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 NCCL_SOCKET_IFNAME=enp1s0f0np0 $toolchain/build/vyb --module-path native/glm53 --module-path native/tensor --module-path native/json --module-path native/torchload --module-path $toolchain/stdlib/network --module-path $toolchain/bindings/cuda native/host/test_glm_device_bf16_tp.vyb" \
        >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
    if [[ $rank == 0 ]]; then sleep 4; fi
done
rc=0
for rank in 0 1; do
    wait "${pids[rank]}" || rc=1
    grep -q "^GLM_BF16_TP_EXACT rank=$rank " "$out/rank$rank.log" || rc=1
done
cat "$out"/rank{0,1}.log
exit "$rc"
