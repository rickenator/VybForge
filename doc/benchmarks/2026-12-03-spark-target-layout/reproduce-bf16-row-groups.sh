#!/usr/bin/env bash
set -euo pipefail
source_tree=$(cat /tmp/vybforge-batched-experts.path)
root=$(mktemp -d /tmp/vybforge-bf16-row-groups-frozen.XXXXXXXX)
git -C "$source_tree" worktree add --detach "$root" "$1"
cd "$root"

C=/tmp/vyb-multiline-borrow
VYB_STDLIB="$C/stdlib" make -f native/Makefile VYB="$C/build/vyb-short-circuit" "$root/native/build/glm_bf16_row.ptx"
base="$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201"
out="$base/device-bf16-row-groups-v1"
mkdir "$out"
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"

stage=/tmp/vybforge-device-bf16-row-groups-v1
toolchain=/srv/models/vybforge/toolchains/vyb-d78b0f69
expected=6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f
fixture=/tmp/vybforge-bf16-wide-fixture.bin
cat /tmp/vybforge-bf16-mma-fixture.bin /tmp/vybforge-bf16-mma-fixture.bin >"$fixture"
bundle=$(mktemp /tmp/vybforge-bf16-row-groups.XXXXXXXX.tar)
test_source=native/host/test_glm_bf16_column_pairs.vyb
ptx=native/build/glm_bf16_row.ptx
tar -cf "$bundle" native/{tensor,glm53,torchload,json}/*.vyb "$test_source" "$ptx"
sha256sum "$bundle" "$ptx" "$fixture" >"$out/input.sha256"

exec 8>/tmp/vybforge_tppair.lock
flock -w 7200 8
nodes=(lefty.tail62b3b3.ts.net righty.tail62b3b3.ts.net)
for node in "${nodes[@]}"; do
    got=$(ssh -o ConnectTimeout=5 "$node" "sha256sum $toolchain/build/vyb")
    [[ ${got%% *} == "$expected" ]] || exit 3
    ssh -o ConnectTimeout=5 "$node" "mkdir $stage"
    scp -q "$bundle" "$node:$stage/input.tar"
    scp -q "$fixture" "$node:$stage/input.bin"
    ssh -o ConnectTimeout=5 "$node" "cd $stage && tar -xf input.tar"
done

program=(
    "$toolchain/build/vyb"
    --module-path native/glm53
    --module-path native/tensor
    --module-path native/torchload
    --module-path native/json
    --module-path "$toolchain/bindings/cuda"
    "$test_source"
)
for threads in 256; do
    pids=()
    for rank in 0 1; do
        printf -v launch '%q ' timeout -k 15s 180s env \
            "VYB_STDLIB=$toolchain/stdlib" \
            "VYBFORGE_BF16_PAIRS_FIXTURE=$stage/input.bin" \
            "VYBFORGE_BF16_PAIRS_ROWS=16" \
            "VYBFORGE_BF16_PROBE_ROW_GROUPS=1" \
            "VYBFORGE_BF16_PROBE_K4=1" \
            "VYBFORGE_BF16_PROBE_THREADS=$threads" \
            "RANK=$rank" "${program[@]}"
        ssh -o ConnectTimeout=5 "${nodes[rank]}" "cd $stage && $launch" \
            >"$out/rank$rank-threads$threads.log" 2>&1 &
        pids+=("$!")
    done
    rc=0
    for rank in 0 1; do
        wait "${pids[rank]}" || rc=1
        grep -q '^GLM_BF16_PAIRS_EXACT' "$out/rank$rank-threads$threads.log" || rc=1
    done
    cat "$out"/rank*-threads"$threads".log
    if ((rc != 0)); then exit "$rc"; fi
done
