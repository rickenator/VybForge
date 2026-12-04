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

The independent repeat at the same source reached 18.1223 tokens/s
on code and 17.6579 on math. Both numerical captures and all 1,280
caller IDs matched again.

The fourth code round emitted three tokens on both ranks in the packed
DFlash baseline trace and with projection prefetch. Exclusive
projection time fell from 11.615–12.976 ms to 9.552–9.558 ms. The target
round took 134.469–134.472 ms, compared with 140.957–140.960 ms in the
baseline trace. Other stages also varied.
