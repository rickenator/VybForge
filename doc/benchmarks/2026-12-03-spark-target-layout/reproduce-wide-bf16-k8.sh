#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    printf 'Usage: %s RUN_TAG\n' "$0" >&2
    exit 2
fi
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
[[ -z $(git status --porcelain) ]]
source_commit=$(git rev-parse HEAD)
base=$(realpath -m "${VYBFORGE_BENCH_ARTIFACT_ROOT:-$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201}")
root=$(mktemp -d /tmp/vybforge-wide-release.XXXXXXXX)
git worktree add --detach "$root" "$source_commit"
repo=$root
cd "$repo"
tag=$1
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
make -j3 -f native/Makefile VYB="$compiler" glm53-ptx

native=(
    env -i "HOME=$HOME" "PATH=$PATH" "VYB_STDLIB=$VYB_STDLIB"
    TP_DEVICE_LOCK_WAIT=7200
    VYBFORGE_DEVICE_BF16_LAYOUT=coalesced
    VYBFORGE_DEVICE_EXL3_STAGE=paired-fused-reduce
    VYBFORGE_DEVICE_EXL3_WARP_HADAMARD=1
    "VYBFORGE_DEVICE_EXL3_WARP_LOAD=${VYBFORGE_BENCH_EXL3_WARP_LOAD:-1}"
    "VYBFORGE_DEVICE_EXL3_PANEL=${VYBFORGE_BENCH_EXL3_PANEL:-0}"
    "VYBFORGE_DEVICE_EXL3_REGISTER_LIMIT=${VYBFORGE_BENCH_EXL3_REGISTER_LIMIT:-0}"
    VYBFORGE_DEVICE_DENSE_SHARDS=1
    VYBFORGE_DEVICE_FFN_K4=1
    VYBFORGE_DEVICE_ATTN_K4=1
    "VYBFORGE_DEVICE_WIDE_TARGET_K8=${VYBFORGE_BENCH_WIDE_TARGET_K8:-1}"
    VYBFORGE_DEVICE_HC_BALANCE=parallel
    "VYBFORGE_DEVICE_HC_LIVE=${VYBFORGE_BENCH_HC_LIVE:-1}"
    VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded
    VYBFORGE_DEVICE_DSA_LAYOUT=head-sharded
    VYBFORGE_DEVICE_KDA_BETA_STAGE=products
    VYBFORGE_DEVICE_KDA_ROTATE=1
    VYBFORGE_DEVICE_KDA_RECOMPUTE=1
    VYBFORGE_DEVICE_KDA_COMPACT=1
    VYBFORGE_DEVICE_KDA_PACKED=1
    VYBFORGE_DEVICE_KDA_LIVE=1
    VYBFORGE_DEVICE_KDA_STATE_LIVE=1
    VYBFORGE_DEVICE_FFN_LIVE=1
    VYBFORGE_DEVICE_DSA_LIVE=1
    VYBFORGE_DEVICE_ROUTER_LIVE=1
    VYBFORGE_DEVICE_ROUTER_STAGE=1
    VYBFORGE_DEVICE_ROUTER_WARPS=1
    VYBFORGE_DEVICE_ROUTER_PRODUCTS=1
    VYBFORGE_DEVICE_ROUTE_PREFIX=1
    VYBFORGE_DEVICE_LOAD_PIPELINE=1
    VYBFORGE_DEVICE_FAST_PLAN=1
    VYBFORGE_DEVICE_SHARED_OVERLAP=1
    VYBFORGE_DEVICE_SHARED_SHARDS=1
    VYBFORGE_DEVICE_HEAD_PACKED=1
    VYBFORGE_DEVICE_DSA_BATCH=1
    VYBFORGE_DEVICE_DSA_PANEL=1
    VYBFORGE_DEVICE_DSA_OVERLAP=1
    VYBFORGE_DEVICE_KDA_OVERLAP=1
    VYBFORGE_DEVICE_STACK_REPLAY=0
)
if [[ -n ${SSH_AUTH_SOCK:-} ]]; then native+=("SSH_AUTH_SOCK=$SSH_AUTH_SOCK"); fi

gate="$base/$tag-gate"
"${native[@]}" VYBFORGE_DEVICE_GATE_ACTIVE_PREFIX=1 VYBFORGE_DEVICE_GATE_ROWS=16 VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
    bash scripts/device_gate_pair.sh "$tag-gate" "$gate"
(cd "$gate" && sha256sum -c "$repo/doc/benchmarks/2026-12-03-spark-target-layout/target-gate/numeric.sha256") |
    tee "$gate/numeric-check.log"

if [[ ${VYBFORGE_BENCH_GATE_ONLY:-0} == 1 ]]; then exit 0; fi

trial="$base/$tag-cli"
"${native[@]}" VYBFORGE_DEVICE_SPEC_MODE=lookup-sixteen "VYBFORGE_DEVICE_ARTIFACTS=$trial" \
    bash scripts/device_pair.sh code 40 "$tag-cli"
for rank in 0 1; do
    grep -aq "^GLM_DEVICE_GENERATE_DONE rank=$rank emitted=40$" "$trial/rank$rank.log"
done
gold="$repo/doc/benchmarks/2026-12-02-spark-paired-fixed-http/code-1.json"
verify=("$compiler" --module-path native/json --module-path native/tokenizer
    --module-path "$VYB_STDLIB/network" native/host/glm_bench.vyb)
VYBFORGE_BENCH_WORKLOAD=code VYBFORGE_BENCH_MODE=speculative VYBFORGE_BENCH_CLI_TOKENS=40 \
    VYBFORGE_BENCH_FROM_NATIVE_LOG="$trial/rank0.log" VYBFORGE_BENCH_TRACE="$trial/code-40.json" \
    "${verify[@]}" | tee "$trial/spot-timing.log"
python3 - "$gold" "$trial/code-40.greedy.json" <<'PY'
import json
import sys
from pathlib import Path

reference = json.loads(Path(sys.argv[1]).read_text())
for field in ("token_ids", "arrival_ms"):
    assert len(reference[field]) >= 40
    reference[field] = reference[field][:40]
Path(sys.argv[2]).write_text(json.dumps(reference, separators=(",", ":")) + "\n")
PY
VYBFORGE_BENCH_WORKLOAD=code VYBFORGE_BENCH_PARITY_GREEDY="$trial/code-40.greedy.json" \
    VYBFORGE_BENCH_PARITY_SPECULATIVE="$trial/code-40.json" "${verify[@]}" | tee "$trial/parity.log"
grep -q '^BENCH_PARITY_OK workload=code tokens=40$' "$trial/parity.log"
