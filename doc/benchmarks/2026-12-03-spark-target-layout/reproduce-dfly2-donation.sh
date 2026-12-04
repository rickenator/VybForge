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

compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
expected_compiler=0f544e9efaaa5cc16b860e1d57ad95ac566764f4c344a4ed2775fa59911273bb
actual=$(sha256sum "$compiler")
[[ ${actual%% *} == "$expected_compiler" ]]
ptx=native/build/dsa_mla.ptx
mkdir -p native/build
VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib "$compiler" --kernel native/kernels/dsa_mla.vyb --ptx "$ptx"
driver=native/host/test_glm_device_dsa.vyb
bundle=$(mktemp /tmp/vybforge-dfly2-donation.XXXXXXXX.tar)
tar -cf "$bundle" "$driver" native/glm53/glm_device_dsa.vyb native/tensor/*.vyb "$ptx"
sha256sum "$driver" "$ptx" >"$out/input.sha256"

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
    ssh -x "$node" "mkdir $stage"
    scp -q "$bundle" "$node:$stage/input.tar"
done
for rank in 0 1; do
    launch=(timeout -k 15s 300s env "VYB_STDLIB=$toolchain/stdlib" "$toolchain/build/vyb"
        --module-path native/glm53 --module-path native/tensor
        --module-path "$toolchain/bindings/cuda" "$driver")
    printf -v command '%q ' "${launch[@]}"
    ssh -x "${nodes[$rank]}" "cd $stage && tar -xf input.tar && $command" >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
done
failed=0
for rank in 0 1; do
    wait "${pids[$rank]}" || failed=1
    grep -qx 'GLM_DEVICE_DSA_DONATION_OK rows=1..5' "$out/rank$rank.log" || failed=1
    grep -qx 'GLM_DEVICE_DSA_OK rows=1..5 recovered_complete_pool_and_tail' "$out/rank$rank.log" || failed=1
done
cat "$out"/rank{0,1}.log
exit "$failed"
