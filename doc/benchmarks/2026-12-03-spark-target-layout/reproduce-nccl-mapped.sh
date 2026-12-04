#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN_TAG\n' "$0" >&2
    exit 2
fi
tag=$1
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
[[ -z $(git status --porcelain) ]]
base="$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201"
out="$base/$tag"
mkdir "$out"
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"
stage="/tmp/vybforge-nccl-$tag"
toolchain=/srv/models/vybforge/toolchains/vyb-d78b0f69
expected=6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f
bundle=$(mktemp /tmp/vybforge-nccl-exchange.XXXXXXXX.tar)
tar -cf "$bundle" native/nccl/nccl_exchange.vyb native/glm53/glm_device_rank.vyb native/tensor/*.vyb
sha256sum "$bundle" native/nccl/nccl_exchange.vyb >"$out/input.sha256"

exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
for rank in 0 1; do
    node=${nodes[rank]}
    got=$(ssh -x "$node" "sha256sum $toolchain/build/vyb")
    [[ ${got%% *} == "$expected" ]] || exit 3
    ssh -x "$node" "mkdir $stage && dpkg-query -W libnccl2 libibverbs1" >"$out/rank$rank-packages.txt"
    scp -q "$bundle" "$node:$stage/input.tar"
    ssh -x "$node" "cd $stage && tar -xf input.tar"
done

program=(
    "$toolchain/build/vyb"
    --module-path native/glm53
    --module-path native/tensor
    --module-path "$toolchain/stdlib/network"
    --module-path "$toolchain/bindings/cuda"
    native/nccl/nccl_exchange.vyb
)
port=18591
for config in AUTO-device LL-device Simple-device AUTO-mapped AUTO-device-repeat; do
    protocol=${config%%-*}
    candidate=${config#*-}
    layout=${candidate%-repeat}
    protocol_env=()
    if [[ $protocol != AUTO ]]; then protocol_env+=("NCCL_PROTO=$protocol"); fi
    pids=()
    for rank in 0 1; do
        printf -v launch '%q ' timeout -k 10s 120s env \
            "VYB_STDLIB=$toolchain/stdlib" "RANK=$rank" "PORT=$port" \
            "NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0" "NCCL_SOCKET_IFNAME=enp1s0f0np0" \
            "NCCL_DEBUG=INFO" "NCCL_DEBUG_SUBSYS=INIT,NET,REG,TUNING" "${protocol_env[@]}" \
            "VYBFORGE_NCCL_EXCHANGE=$layout" "${program[@]}"
        ssh -x -o ConnectTimeout=5 "${nodes[rank]}" "cd $stage && $launch" \
            >"$out/$config-rank$rank.log" 2>&1 &
        pids+=("$!")
        if ((rank == 0)); then sleep 4; fi
    done
    for rank in 0 1; do
        rc=0
        wait "${pids[rank]}" || rc=$?
        exact=$(grep -c '^NCCL_EXCHANGE_EXACT ' "$out/$config-rank$rank.log" || true)
        printf '%s rank=%s exit=%s exact_payloads=%s\n' "$config" "$rank" "$rc" "$exact" >>"$out/status"
    done
    port=$((port + 1))
done
cat "$out/status"
[[ $(grep -cE '^AUTO-device(-repeat)? rank=.* exit=0 exact_payloads=4$' "$out/status") -eq 4 ]]
