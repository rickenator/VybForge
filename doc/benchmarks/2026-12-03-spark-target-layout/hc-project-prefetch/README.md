# Hyperconnection projection prefetch

The resident projection at d544f44 issues four independent loads for
activations and checkpoint weights before their first dependent
arithmetic. Each lane keeps the original FP64 accumulation order.

| Workload | Tokens/s | Time to first token |
| --- | ---: | ---: |
| Code median | 18.1109 | See serving report |
| Math median | 17.6449 | 2.862–2.888 s |
| Long code | 17.9038 | 6.476 s |
| Long math | 16.9093 | 7.060 s |

Both 45-layer numerical files match the frozen references. Each Spark
completed all eight requests. All 1,280 emitted tokens match greedy.
Each of the three short runs per workload times its final 144 tokens.
Sampled device memory peaked at 129,778,049,024 bytes on Lefty and
129,790,234,624 on Righty.

From a clean checkout of d544f44 on Godzilla:

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 VYBFORGE_BENCH_HC_PREFETCH=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```
