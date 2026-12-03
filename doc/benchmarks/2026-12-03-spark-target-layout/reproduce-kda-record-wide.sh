#!/usr/bin/env bash
set -euo pipefail
root=$(mktemp -d /tmp/vybforge-kda-record-probe.XXXXXXXX)
source_tree=$(cat /tmp/vybforge-batched-experts.path)
git -C "$source_tree" worktree add --detach "$root" "$1"
cd "$root"
base=$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201
out="$base/device-kda-rollback-wide-v1"
mkdir "$out"
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
ptx=native/build/glm_kda_batch.ptx
program=native/host/test_glm_kda_rollback_records.vyb
make -f native/Makefile VYB="$compiler" "$root/$ptx"
bundle=$(mktemp /tmp/vybforge-kda-rollback-records.XXXXXXXX.tar)
tar -cf "$bundle" native/tensor/*.vyb "$program" "$ptx"
sha256sum "$bundle" "$program" "$ptx" >"$out/input.sha256"
exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
stage=/tmp/vybforge-kda-rollback-wide-v1
toolchain=/srv/models/vybforge/toolchains/vyb-d78b0f69
expected=6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f
launch=(timeout -k 15s 180s env VYBFORGE_KDA_RECORD_PROBE_ROWS=16 "VYB_STDLIB=$toolchain/stdlib" "$toolchain/build/vyb"
    --module-path native/tensor --module-path "$toolchain/bindings/cuda" "$program")
printf -v command '%q ' "${launch[@]}"
pids=()
for rank in 0 1; do
    node=${nodes[$rank]}
    got=$(ssh -x "$node" "sha256sum $toolchain/build/vyb")
    [[ ${got%% *} == "$expected" ]]
    ssh -x "$node" "mkdir $stage"
    scp -q "$bundle" "$node:$stage/input.tar"
    ssh -x "$node" "cd $stage && tar -xf input.tar && $command" >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
done
failed=0
for rank in 0 1; do
    wait "${pids[$rank]}" || failed=1
    grep -q '^GLM_KDA_ROLLBACK_RECORD_EXACT' "$out/rank$rank.log" || failed=1
done
cat "$out"/rank{0,1}.log
exit "$failed"
