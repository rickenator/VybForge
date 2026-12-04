# Aligned BF16 layout in the four-row target

The native target now has an opt-in layout that issues one aligned
128-bit load per eight checkpoint words. The ordered split arithmetic,
draft implementation, and target checkpoint are identical to the
shared-denominator baseline.

Source a49e7ee reached 18.4924 tokens/s on code and 18.0429 on math.
Extended code and math reached 18.2579 and 17.1612 tokens/s.
Each short run measured 144 emitted tokens after warmup, with three
runs per workload. Both 45-layer captures and tree rollback passed.
All 1,280 caller IDs matched greedy.

Sampled device peaks were 129,580,847,104 bytes on Lefty and
129,394,659,328 on Righty. The report and native receipts include
first-token time and caller intervals.

Run from a clean checkout of a49e7ee on Godzilla:

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 VYBFORGE_BENCH_HC_DEFER_NORM=1 \
  VYBFORGE_BENCH_TARGET_K8=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```

The clean repeat matched both captures and all 1,280 caller IDs.
The code median was 18.5019 tokens/s.
The math median was 18.1223 tokens/s.
