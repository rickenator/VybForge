# Fused EXL3 reduction paired generation pilot

Source bb73a49ece5718dff14fd23bb2384f70b51fd22e. Both DGX Sparks ran
the resident 45-layer target with native checkpoint MTP, head-sharded
KDA and DSA, parallel hyperconnection balancing and fused EXL3
reduction. The 138-tensor numerical capture of each rank remains
byte-identical to the reference. The raw numeric capture digests and
the rank logs record that gate.

| Metric | Coding pilot |
| --- | ---: |
| Emitted output tokens | 160 |
| Measured output tokens | 144 |
| Accepted output tokens/s | 7.50704 |
| TTFT (ms) | 7627 |
| Decode p50 (ms) | 227 |
| Decode p95 (ms) | 248 |
| Target rounds | 89 |
| Accepted draft proposals | 70 of 88 |

Every emitted token ID matched the paired greedy receipt. Both ranks
returned success. The recorded caller was the native CLI. The release
test uses repeated HTTP admission and generation on both frozen
workloads and their extended contexts.

From a clean checkout on Godzilla with the pinned checkpoint and Spark
toolchain:

```bash
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
make -j2 -f native/Makefile VYB=/tmp/vyb-multiline-borrow/build/vyb-short-circuit glm53-ptx
export VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded VYBFORGE_DEVICE_DSA_LAYOUT=head-sharded
export VYBFORGE_DEVICE_BF16_LAYOUT=coalesced VYBFORGE_DEVICE_EXL3_STAGE=paired-fused-reduce
export VYBFORGE_DEVICE_HC_BALANCE=parallel VYBFORGE_DEVICE_LOAD_PIPELINE=1 TP_DEVICE_LOCK_WAIT=7200
bash scripts/device_gate_pair.sh reduce-pilot-reference /tmp/reduce-pilot-numeric
export VYBFORGE_DEVICE_SPEC_MODE=mtp VYBFORGE_DEVICE_ARTIFACTS=/tmp/reduce-pilot-cli
bash scripts/device_pair.sh code 160 reduce-pilot-cli
V=/tmp/vyb-multiline-borrow
B=/tmp/reduce-pilot-cli
VYBFORGE_BENCH_MODE=speculative VYBFORGE_BENCH_WORKLOAD=code \
    VYBFORGE_BENCH_FROM_NATIVE_LOG="$B/rank0.log" VYBFORGE_BENCH_TRACE="$B/native-cli.json" \
    "$V/build/vyb-short-circuit" --module-path native/json --module-path native/tokenizer \
    --module-path "$V/stdlib/network" native/host/glm_bench.vyb
VYBFORGE_BENCH_WORKLOAD=code \
    VYBFORGE_BENCH_PARITY_GREEDY=doc/benchmarks/2026-12-02-spark-paired-fixed-http/code-1.json \
    VYBFORGE_BENCH_PARITY_SPECULATIVE="$B/native-cli.json" \
    "$V/build/vyb-short-circuit" --module-path native/json --module-path native/tokenizer \
    --module-path "$V/stdlib/network" native/host/glm_bench.vyb
```
