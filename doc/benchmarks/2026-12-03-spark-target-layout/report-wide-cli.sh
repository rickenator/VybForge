#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || ! -d $1 ]]; then
    printf 'Usage: %s ARTIFACT_DIRECTORY\n' "$0" >&2
    exit 2
fi
out=$(realpath "$1")
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
for rank in 0 1; do
    grep -q "^GLM_DEVICE_GENERATE_DONE rank=$rank emitted=40" "$out/rank$rank.log"
done
benchmark=("$compiler" --module-path native/json --module-path native/tokenizer
    --module-path "$VYB_STDLIB/network" native/host/glm_bench.vyb)
export VYBFORGE_BENCH_WORKLOAD=code
VYBFORGE_BENCH_MODE=speculative VYBFORGE_BENCH_CLI_TOKENS=40 \
    VYBFORGE_BENCH_FROM_NATIVE_LOG="$out/rank0.log" VYBFORGE_BENCH_TRACE="$out/code-40.json" \
    "${benchmark[@]}" | tee "$out/spot-timing.log"
VYBFORGE_BENCH_PARITY_PREFIX=40 \
    VYBFORGE_BENCH_PARITY_GREEDY="$repo/doc/benchmarks/2026-12-02-spark-paired-fixed-http/code-1.json" \
    VYBFORGE_BENCH_PARITY_SPECULATIVE="$out/code-40.json" "${benchmark[@]}" | tee "$out/parity.log"
