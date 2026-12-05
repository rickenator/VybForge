# Screened router in native serving

Source 1029b1a uses certified router intervals in the adaptive two-
and four-row verifier. Both 45-layer numeric captures, the mixed
rollback check, and all 1,280 caller-visible output IDs match the
frozen references.

| Workload | Median native tok/s | Extended context tok/s |
| --- | ---: | ---: |
| Code | 19.5785 | 18.3136 |
| Math | 18.7891 | 16.3897 |

The prior native baseline remains faster at 19.9584 on code and
19.3081 on math. The release report includes decode and first-token
latencies and peak device bytes. Each fixed median covers three
single-stream requests of 160 generated and 144 timed tokens.

From source 1029b1a in a clean Godzilla checkout with the pinned
compiler and paired checkpoints staged:

```bash
VYBFORGE_BENCH_ROUTER_INTERVAL=1 \
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_DFLASH_Q4_QUERY_OUTPUT=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_KDA_PHASED=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
VYBFORGE_BENCH_KDA_PREPARE_BATCH=1 \
VYBFORGE_BENCH_ROUTE_GROUP_PARALLEL=1 \
VYBFORGE_BENCH_DFLASH_ADAPTIVE=1 \
VYBFORGE_BENCH_DFLASH_CONTEXT_OVERLAP=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  NEW_RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```
