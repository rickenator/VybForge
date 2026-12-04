#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN_TAG\n' "$0" >&2
    exit 2
fi
run=$1
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
out=$(realpath -m "${VYBFORGE_BENCH_ARTIFACT_ROOT:-$repo/artifacts/tp2}/$run")
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
sha=0f544e9efaaa5cc16b860e1d57ad95ac566764f4c344a4ed2775fa59911273bb
actual=$(sha256sum "$compiler")
[[ ${actual%% *} == "$sha" ]]
mkdir -p native/build
VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib "$compiler" --kernel native/kernels/lm_head.vyb --ptx native/build/lm_head.ptx
mkdir -p "$(dirname "$out")"
mkdir "$out"
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"
stage="/tmp/vybforge-head-packed-$run"
toolchain=${TP_VYB_DIR:-/srv/models/vybforge/toolchains/vyb-d78b0f69}
expected=${TP_VYB_SHA256:-6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f}
nodes=("${TP_LEFTY:-lefty.tail62b3b3.ts.net}" "${TP_RIGHTY:-righty.tail62b3b3.ts.net}")
ptx=(native/build/lm_head.ptx)
bundle=$(mktemp "/tmp/vybforge-head-packed-$run.XXXXXXXX.tar")
tar -cf "$bundle" native/{tensor,glm53,torchload,json}/*.vyb native/host/test_glm_head_packed.vyb "${ptx[@]}"
sha256sum "$bundle" "${ptx[@]}" >"$out/input.sha256"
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
        "cd $stage && timeout -k 15s 240s env VYB_STDLIB=$toolchain/stdlib VYBFORGE_HEAD_PIPELINE_PROBE=1 RANK=$rank $toolchain/build/vyb --module-path native/glm53 --module-path native/tensor --module-path native/json --module-path native/torchload --module-path $toolchain/stdlib/network --module-path $toolchain/bindings/cuda native/host/test_glm_head_packed.vyb" \
        >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
done
rc=0
for rank in 0 1; do
    wait "${pids[rank]}" || rc=1
    grep -q "^GLM_HEAD_PACKED_TIME rank=$rank .*trial=3 " "$out/rank$rank.log" || rc=1
done
cat "$out"/rank{0,1}.log
exit "$rc"
