# Paired DGX Sparks GLM-5.3 Flash benchmark

Source aba6461fd39d13cc2e9c650ede6537a66c758333. Both ranks used the frozen EXL3 checkpoint and the same tokenizer, prompts, context settings and greedy acceptance rules as the previous [paired HTTP suite](../2026-12-02-spark-paired-fixed-http/). The experimental native checkpoint MTP path drafts one token per round. The frozen verifier excludes the first 16 emitted token arrivals from throughput.

| Workload | Measured runs (accepted tok/s) | Median | TTFT range (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Code | 4.15153, 4.14520, 4.13235 | 4.14520 | 12023–12103 | 417–418 | 441–443 |
| Math | 4.10900, 4.10924, 4.10315 | 4.10900 | 16641–16679 | 420 | 446–448 |
| Extended code | 4.24178 | 4.24178 | 38251 | 428 | 452 |
| Extended math | 3.91773 | 3.91773 | 41703 | 433 | 454 |

Both rank logs finish with request 8 complete. The parity verifier matched all 160 output IDs on every request. The code runs accepted 70 of 88 proposals. Math accepted 69 of 90. The extended code and math runs accepted 74 of 84 and 68 of 91, respectively. `memory-peaks.log` reports sampler maxima rather than a continuous high-water mark for CUDA-visible device use. The native release report fails the 100 accepted tok/s predicate.

From a clean checkout of the source commit on Godzilla, using the kernel toolchain and the paired checkpoint and Spark compiler from the prior receipt:

```bash
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
make -j2 -f native/Makefile VYB=/tmp/vyb-multiline-borrow/build/vyb-short-circuit glm53-ptx
export VYBFORGE_DEVICE_BF16_LAYOUT=coalesced VYBFORGE_DEVICE_EXL3_STAGE=paired-fixed
export VYBFORGE_DEVICE_HTTP=1 VYBFORGE_DEVICE_SPEC_MODE=mtp TP_DEVICE_LOCK_WAIT=7200
export VYBFORGE_DEVICE_ARTIFACTS=/tmp/vybforge-mtp-http-reproduction
bash scripts/device_pair.sh code 160 mtp-http-reproduction
```

Replay the throughput and parity verifiers on the recorded traces:

```bash
V=/tmp/vyb-multiline-borrow
B=doc/benchmarks/2026-12-02-spark-mtp-http
A=doc/benchmarks/2026-12-02-spark-paired-fixed-http
run_verifier() {
    "$V/build/vyb-short-circuit" --module-path native/json --module-path native/tokenizer \
        --module-path "$V/stdlib/network" native/host/glm_bench.vyb
}
for trace in "$B"/*.json; do
    name=${trace##*/}
    workload=${name%.json}
    VYBFORGE_BENCH_WORKLOAD="${workload%-*}" VYBFORGE_BENCH_PARITY_GREEDY="$A/$name" \
        VYBFORGE_BENCH_PARITY_SPECULATIVE="$trace" VYBFORGE_BENCH_PARITY_CANDIDATE_MODE=speculative run_verifier
done
VYBFORGE_BENCH_MODE=speculative VYBFORGE_BENCH_REPORT_DIR="$B" run_verifier
```
