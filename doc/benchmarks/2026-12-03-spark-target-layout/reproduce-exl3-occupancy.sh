#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]+$ ]]; then
    printf 'Usage: %s RUN_TAG ARTIFACT_DIRECTORY\n' "$0" >&2
    exit 2
fi
stage="/tmp/vybforge-exl3-occupancy-$1"
out=$(realpath -m "$2")
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
[[ -z $(git status --porcelain) ]]
mkdir "$out"
git rev-parse HEAD >"$out/commit"
toolchain=/srv/models/vybforge/toolchains/vyb-d78b0f69
expected=6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f
test_source=native/host/test_glm_exl3_occupancy.vyb
ptx=(native/build/{glm_exl3_stage_fused_reduce16,glm_exl3_stage_fused_reduce_panel}.ptx)
bundle=$(mktemp /tmp/vybforge-exl3-occupancy.XXXXXXXX.tar)
tar -cf "$bundle" native/tensor/*.vyb "$test_source" "${ptx[@]}"
sha256sum "$test_source" "${ptx[@]}" >"$out/input.sha256"

exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
for rank in 0 1; do
    node=${nodes[rank]}
    actual=$(ssh -x -o ConnectTimeout=5 "$node" "sha256sum $toolchain/build/vyb")
    [[ ${actual%% *} == "$expected" ]] || exit 3
    ssh -x -o ConnectTimeout=5 "$node" "mkdir $stage"
    scp -q "$bundle" "$node:$stage/input.tar"
    ssh -x -o ConnectTimeout=5 "$node" "cd $stage && tar -xf input.tar"
    printf -v launch '%q ' timeout 45s env "RANK=$rank" "VYB_STDLIB=$toolchain/stdlib" \
        "VYBFORGE_DEVICE_EXL3_REGISTER_LIMIT=${VYBFORGE_DEVICE_EXL3_REGISTER_LIMIT:-0}" \
        "$toolchain/build/vyb" --module-path native/tensor --module-path "$toolchain/bindings/cuda" "$test_source"
    ssh -x -o ConnectTimeout=5 "$node" "cd $stage && $launch" >"$out/rank$rank.log" 2>&1
    [[ $(grep -c "^EXL3_OCCUPANCY rank=$rank " "$out/rank$rank.log") -eq 4 ]]
done
