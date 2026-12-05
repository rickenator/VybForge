# Combined wide target verifier

Source 5cceaa1 combines interval-screened expert routing and vocabulary
projection with the 128-thread EXL3 panel. Both 45-layer numerical
captures and rollback checks pass. The fixed code and math diagnostics
each verify ten windows, accept all 149 supplied proposals, and
match all 160 emitted IDs.

| Workload | Measured tokens | Verifier tokens/s | TTFT | p95 positive gap |
| --- | ---: | ---: | ---: | ---: |
| Code | 144 | 40.2459 | 2,761 ms | 418 ms |
| Math | 144 | 40.2797 | 3,364 ms | 411 ms |

Proposals are supplied to this diagnostic. These rates report target
verification with perfect draft acceptance and no draft model.
Use the separate fixed HTTP suite to measure single-stream serving.

The separate Nsight run recorded a 407.006 ms target window containing
16 emitted IDs. GPU activity covered more than 403 ms on each rank.
Routed EXL3 matvecs accounted for 132.829 ms of exclusive GPU time
on Lefty and 123.719 ms on Righty. The per-rank breakdown includes
dense BF16 projections, KDA, DSA, hyperconnections, routing and
collective time. The Nsight capture perturbs the surrounding CLI
latencies, so use the uninstrumented runs for throughput.

From the clean source on Godzilla with the frozen toolchains and
paired checkpoints staged:

```bash
export VYBFORGE_BENCH_ORACLE_HEAD_INTERVAL=1
export VYBFORGE_BENCH_ORACLE_ROUTER_INTERVAL=1
export VYBFORGE_BENCH_ORACLE_EXL3_THREADS=128
runner=doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verifier-oracle.sh
VYBFORGE_BENCH_ORACLE_NUMERIC_GATE=1 bash "$runner" NEW_CODE_TAG code
bash "$runner" NEW_MATH_TAG math
VYBFORGE_DEVICE_NSYS=1 bash "$runner" NEW_PROFILE_TAG code
```
