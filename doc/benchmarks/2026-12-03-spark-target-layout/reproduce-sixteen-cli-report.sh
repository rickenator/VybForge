#!/usr/bin/env bash
set -euo pipefail
cd "$(cat /tmp/vybforge-batched-experts.path)"
base="$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201"
out=doc/benchmarks/2026-12-03-spark-target-layout
gold=doc/benchmarks/2026-12-02-spark-paired-fixed-http
src="$base/device-lookup-sixteen-cli-v1"
dst="$out/sixteen-cli"
compiler=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
mkdir -p "$dst"
cp "$src"/{commit,source-status,input.sha256,rank0.log,rank1.log} "$dst/"
for rank in 0 1; do
    grep -q "^GLM_DEVICE_GENERATE_DONE rank=$rank emitted=40" "$dst/rank$rank.log"
done
benchmark() {
    "$compiler" --module-path native/json --module-path native/tokenizer \
        --module-path "$VYB_STDLIB/network" native/host/glm_bench.vyb
}
rc=0
VYBFORGE_BENCH_MODE=speculative VYBFORGE_BENCH_WORKLOAD=code \
    VYBFORGE_BENCH_FROM_NATIVE_LOG="$dst/rank0.log" VYBFORGE_BENCH_TRACE="$dst/code-40.json" \
    benchmark >"$dst/report.log" || rc=$?
[[ $rc -eq 5 && -s "$dst/code-40.json" ]]
python3 - "$gold/code-1.json" "$dst/code-40.greedy.json" "$dst/code-40.json" <<'PY' | tee "$dst/spot-timing.log"
import json
from pathlib import Path
import sys

golden, receipt, candidate = map(Path, sys.argv[1:4])
trace = json.loads(golden.read_text())
for key in ("token_ids", "arrival_ms"):
    trace[key] = trace[key][:40]
receipt.write_text(json.dumps(trace, separators=(",", ":")) + "\n")
observed = json.loads(candidate.read_text())
times = observed["arrival_ms"]
assert len(times) == 40 and times == sorted(times)
measured = len(times) - 16
duration_ms = times[-1] - times[15]
print(f"SPOT_TIMING width=16 emitted=40 measured={measured} "
      f"ttft_ms={times[0] - observed['started_ms']} decode_ms={duration_ms} "
      f"tokens_per_second={measured * 1000 / duration_ms:.4f}")
PY
VYBFORGE_BENCH_WORKLOAD=code VYBFORGE_BENCH_PARITY_GREEDY="$dst/code-40.greedy.json" \
    VYBFORGE_BENCH_PARITY_SPECULATIVE="$dst/code-40.json" benchmark | tee "$dst/parity.log"
for workload in code math code-context math-context; do
    VYBFORGE_REPLAY_WORKLOAD="$workload" VYBFORGE_REPLAY_GREEDY="$gold/$workload-1.json" \
        "$compiler" --module-path native/glm53 --module-path native/tokenizer \
        --module-path native/json native/host/glm_spec_replay.vyb
done >"$out/sixteen-lookup-replay.log"
cat "$out/sixteen-lookup-replay.log"
