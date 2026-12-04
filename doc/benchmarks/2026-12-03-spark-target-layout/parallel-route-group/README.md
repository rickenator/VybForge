# Parallel grouping of selected experts

Source `e75aefa` gives each selected expert and row a GPU thread.
The rank assignments and route weights retain the serial
expert-first order. Both 45-layer numerical captures, the tree
gate, and retained-prefix rollback passed. All 1,280 emitted IDs
matched native greedy across the eight caller requests.

| Workload | Accepted tokens/s |
| --- | ---: |
| Code, median of three | 19.2051 |
| Math, median of three | 18.7769 |
| Extended code | 18.5950 |
| Extended math | 16.9074 |

Each request timed 144 of its 160 generated tokens. Peak sampled
device usage was 129,617,977,344 bytes on Lefty and 129,353,482,240
on Righty.

From a clean checkout of `e75aefa` on Godzilla:

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
VYBFORGE_BENCH_DFLASH_Q4_QUERY_OUTPUT=1 \
VYBFORGE_BENCH_ROUTE_GROUP_PARALLEL=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```
