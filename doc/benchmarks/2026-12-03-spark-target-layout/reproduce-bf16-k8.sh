#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN INPUT_ARTIFACT ARTIFACT_DIRECTORY\n' "$0" >&2
    exit 2
fi
run=$1
fixture=$(realpath "$2")
out=$(realpath -m "$3")
rows=${VYBFORGE_BF16_PAIRS_ROWS:-4}
case "$rows" in 4|16) ;; *) exit 2 ;; esac
[[ $(stat -c %s "$fixture") -ge $((rows * 4096 * 8)) ]] || exit 2
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
make -j3 -f native/Makefile VYB="$compiler" glm53-ptx
mkdir -p "$(dirname "$out")"
mkdir "$out"
git rev-parse HEAD >"$out/commit"
git status --short >"$out/source-status"
stage="/tmp/vybforge-bf16-pairs-$run"
toolchain=${TP_VYB_DIR:-/srv/models/vybforge/toolchains/vyb-d78b0f69}
expected=${TP_VYB_SHA256:-6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f}
nodes=("${TP_LEFTY:-lefty.tail62b3b3.ts.net}" "${TP_RIGHTY:-righty.tail62b3b3.ts.net}")
ptx=(native/build/glm_bf16_row.ptx)
bundle=$(mktemp "/tmp/vybforge-bf16-pairs-$run.XXXXXXXX.tar")
tar -cf "$bundle" native/{tensor,glm53,torchload,json}/*.vyb native/host/test_glm_bf16_column_pairs.vyb "${ptx[@]}"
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
        "cd $stage && timeout -k 15s 240s env VYB_STDLIB=$toolchain/stdlib VYBFORGE_BF16_PROBE_K8=1 VYBFORGE_BF16_PAIRS_ROWS=$rows VYBFORGE_BF16_PAIRS_COLUMNS=${VYBFORGE_BF16_PAIRS_COLUMNS:-4096} VYBFORGE_BF16_PAIRS_SPLITS=${VYBFORGE_BF16_PAIRS_SPLITS:-8} VYBFORGE_BF16_PAIRS_FIXTURE=$stage/input.bin RANK=$rank $toolchain/build/vyb --module-path native/glm53 --module-path native/tensor --module-path native/json --module-path native/torchload --module-path $toolchain/stdlib/network --module-path $toolchain/bindings/cuda native/host/test_glm_bf16_column_pairs.vyb" \
        >"$out/rank$rank.log" 2>&1 &
    pids+=("$!")
done
rc=0
for rank in 0 1; do
    wait "${pids[rank]}" || rc=1
    grep -q "^GLM_BF16_PAIRS_TIME rank=$rank .*trial=3 " "$out/rank$rank.log" || rc=1
done
cat "$out"/rank{0,1}.log
exit "$rc"
