#!/usr/bin/env bash
# Run the native checkpoint MTP probes on the two Sparks.
set -euo pipefail
if [[ $# != 4 || ! $2 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf "Usage: %s {input|attention|draft} RUN FIXTURE ARTIFACT_DIRECTORY\n" "$0" >&2
    exit 2
fi
mode=$1
run=$2
fixture=$(realpath "$3")
artifacts=$(realpath -m "$4")
case "$mode" in
    input|attention) entry=test_glm_device_mtp_input ;;
    draft) entry=test_glm_device_mtp_draft ;;
    *) exit 2 ;;
esac
[[ -s $fixture ]] || exit 2
attention=0
if [[ $mode == attention ]]; then attention=1; fi
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
mkdir -p "$(dirname "$artifacts")"
mkdir "$artifacts"
git rev-parse HEAD >"$artifacts/commit"
git status --short >"$artifacts/source-status"
printf "%s\n" "$mode" >"$artifacts/mode"

stage="/tmp/vybforge-device-mtp-$run"
toolchain=${TP_VYB_DIR:-/srv/models/vybforge/toolchains/vyb-d78b0f69}
expected=${TP_VYB_SHA256:-6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f}
nodes=("${TP_LEFTY:-lefty.tail62b3b3.ts.net}" "${TP_RIGHTY:-righty.tail62b3b3.ts.net}")
peer=${TP_LEFTY_PEER_IP:-192.168.192.1}
port=${TP_DEVICE_PORT:-18524}
kernels=(native/build/{glm_bf16_row,layer,lm_head,dsa_mla,glm_shared_ffn,glm_route_select,exl3,exl3mv,glm_exl3_stage_pair,glm_exl3_stage_trellis,glm_exl3_stage_fused_reduce2}.ptx)
bundle=$(mktemp "/tmp/vybforge-device-mtp-$run.XXXXXXXX.tar")
tar -cf "$bundle" native/{tensor,glm53,torchload,json}/*.vyb "native/host/$entry.vyb" native/exl3/map.bin "${kernels[@]}"
sha256sum "$bundle" "$fixture" "${kernels[@]}" >"$artifacts/input.sha256"

exec 8>/tmp/vybforge_tppair.lock
flock -w "${TP_DEVICE_LOCK_WAIT:-7200}" 8
for node in "${nodes[@]}"; do
    actual=$(ssh -o ConnectTimeout=5 "$node" "sha256sum $toolchain/build/vyb")
    [[ ${actual%% *} == "$expected" ]] || exit 3
    ssh -o ConnectTimeout=5 "$node" "mkdir $stage"
    scp -q "$bundle" "$node:$stage/input.tar"
    scp -q "$fixture" "$node:$stage/fixture.bin"
    ssh -o ConnectTimeout=5 "$node" "cd $stage && tar -xf input.tar"
done

pids=()
for rank in 0 1; do
    ssh -o ConnectTimeout=5 "${nodes[rank]}" \
        "cd $stage && timeout -k 15s 420s env VYB_STDLIB=$toolchain/stdlib VYBFORGE_MTP_ATTENTION_PROBE=$attention VYBFORGE_MTP_INPUT_FIXTURE=$stage/fixture.bin VYBFORGE_DEVICE_EXL3_STAGE=paired-fixed RANK=$rank PORT=$port PEER_IP=$peer NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 NCCL_SOCKET_IFNAME=enp1s0f0np0 $toolchain/build/vyb --module-path native/glm53 --module-path native/tensor --module-path native/json --module-path native/torchload --module-path $toolchain/stdlib/network --module-path $toolchain/bindings/cuda native/host/$entry.vyb" \
        >"$artifacts/rank$rank.log" 2>&1 &
    pids+=("$!")
    if [[ $rank == 0 && $mode == draft ]]; then sleep 4; fi
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
cat "$artifacts"/rank{0,1}.log
exit "$rc"
