# Packed query and output projections in the draft model

Source `3f9f77d` packs only the DFlash2 query and output matrices
for the existing DP4a kernel. The frozen target still verifies every
emitted token. Both ranks matched the full 45-layer captures and
completed eight requests. All 1,280 emitted IDs matched native greedy.

| Workload | Accepted tokens/s | TTFT | p95 arrival gap | Verification rounds |
| --- | ---: | ---: | ---: | ---: |
| Code, median of three | 18.8531 | 1,974–1,988 ms | 153–155 ms | 55 |
| Math, median of three | 18.5639 | 2,793–2,872 ms | 154–155 ms | 57 |
| Extended code | 18.4686 | 6,301 ms | 158 ms | 55 |
| Extended math | 16.7481 | 6,966 ms | 159 ms | 61 |

Each request emitted 160 tokens, with 144 measured arrivals after
warm-up. The sampled device memory peaks were 128,975,462,400 bytes
on Lefty and 129,677,672,448 on Righty. Extended math ran below the
17.2146 tokens/s measured in the previous K8 repeat.

From a clean checkout of `3f9f77d` on Godzilla:

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
VYBFORGE_BENCH_DFLASH_Q4_QUERY_OUTPUT=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```
