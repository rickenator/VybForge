# Smaller shared-memory panels for routed experts

The sixteen-row verifier sizes shared storage for four rows and
replays the weight tile for larger groups. Every row keeps the
original ordered FP32 reduction. The device launch uses 10,304
shared bytes per CTA, compared with 34,880 before.

| Active rows | Earlier projection build | Smaller expert panels | Smaller panels with pipelined loads |
| ---: | ---: | ---: | ---: |
| 1 | 189.558 ms | 189.815 ms | 177.097 ms |
| 2 | 207.529 ms | 196.804 ms | 192.398 ms |
| 4 | 240.432 ms | 226.784 ms | 212.622 ms |
| 8 | 328.559 ms | 292.164 ms | 272.916 ms |
| 12 | 385.006 ms | 352.579 ms | 324.122 ms |
| 16 | 446.623 ms | 406.713 ms | 385.088 ms |

All columns are medians over the six paired GPU-event fixture
timings. Both smaller-panel configurations matched the full frozen
captures and changing-width rollback. The original smaller-panel
CLI run matched 40 greedy IDs and reached 5.45455 tokens/s over 24
timed arrivals with 2,889 ms to first token and 178/196 ms p50/p95
decode gaps. The preceding active projection run reached 5.19143
tokens/s at the same workload.

From a clean checkout of `7e78d30` on Godzilla:

```bash
VYBFORGE_BENCH_EXL3_PANEL=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-wide-bf16-k8.sh RUN_TAG
```

From `41f556b`, add `VYBFORGE_BENCH_EXL3_WARP_LOAD=2` to use the
pipelined warp loads.

The pipelined CLI run matched all 40 greedy IDs and reached 5.61666
tokens/s over 24 timed arrivals, with 2,644 ms TTFT and 173/190 ms
p50/p95 decode gaps. The gate used 41f556b. The CLI recorded the
subsequent documentation-only commit 6ed5c3f, with identical native
source and launchers. [Raw pipeline runs](pipeline/)
