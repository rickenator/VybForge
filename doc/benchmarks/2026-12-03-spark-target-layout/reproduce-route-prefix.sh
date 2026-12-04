#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN_TAG SOURCE_COMMIT\n' "$0" >&2
    exit 2
fi
tag=$1
repo=$(git rev-parse --show-toplevel)
out=$(realpath -m "${VYBFORGE_BENCH_ARTIFACT_ROOT:-$repo/artifacts/tp2}/$tag")
mkdir -p "$(dirname "$out")"
mkdir "$out"

compiler=$(realpath "${VYBFORGE_BENCH_BUILD_VYB:-/tmp/vyb-multiline-borrow/build/vyb-short-circuit}")
expected=0f544e9efaaa5cc16b860e1d57ad95ac566764f4c344a4ed2775fa59911273bb
got=$(sha256sum "$compiler")
[[ ${got%% *} == "$expected" ]]
export VYB_STDLIB=$(realpath "${VYBFORGE_BENCH_BUILD_STDLIB:-/tmp/vyb-multiline-borrow/stdlib}")
root=$(mktemp -d /tmp/vybforge-route-prefix.XXXXXXXX)
git -C "$repo" worktree add --detach "$root" "$2"
cd "$root"
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"
ptx=native/build/glm_route_select.ptx
program=native/host/test_glm_device_route_wide.vyb
make -f native/Makefile VYB="$compiler" "$root/$ptx"
bundle=$(mktemp /tmp/vybforge-route-prefix.XXXXXXXX.tar)
tar -cf "$bundle" native/tensor/*.vyb "$program" "$ptx"
sha256sum "$bundle" "$program" "$ptx" >"$out/input.sha256"

exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
stage="/tmp/vybforge-$tag"
toolchain=/srv/models/vybforge/toolchains/vyb-d78b0f69
expected=6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f
launch=(timeout -k 15s 180s env "VYB_STDLIB=$toolchain/stdlib" "$toolchain/build/vyb"
    --module-path native/tensor --module-path "$toolchain/bindings/cuda" "$program")
printf -v command '%q ' "${launch[@]}"
pids=()
for rank in 0 1; do
    node=${nodes[$rank]}
    got=$(ssh -x "$node" "sha256sum $toolchain/build/vyb")
    [[ ${got%% *} == "$expected" ]]
    ssh -x "$node" "mkdir $stage"
    scp -q "$bundle" "$node:$stage/input.tar"
    ssh -x "$node" "set -e; cd $stage; tar -xf input.tar
        for live in 1 9 15 16; do RANK=$rank VYBFORGE_TEST_ROUTE_ROWS=\$live $command; done" \
        >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
done
failed=0
for rank in 0 1; do
    wait "${pids[$rank]}" || failed=1
    for live in 1 9 15 16; do
        grep -q "^GLM_DEVICE_WIDE_ROUTE_EXACT rank=$rank rows=16 live_rows=$live " "$out/rank$rank.log" || failed=1
    done
done
cat "$out"/rank{0,1}.log
exit "$failed"
