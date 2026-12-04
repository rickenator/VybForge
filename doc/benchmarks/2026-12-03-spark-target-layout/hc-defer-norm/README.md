# Shared hyperconnection denominator

One coefficient warp computes the row denominator in the original
FP64 order. The next GPU kernel divides the 24 dot products by that
denominator before applying the original coefficient transforms.

Source a9182ee reached 18.1841 tokens/s on code and 17.7668 on math.
Extended code and math reached 17.9730 and 16.9851. Both 45-layer
captures and all 1,280 emitted IDs matched the frozen references.
Peak sampled device usage was 129,907,568,640 bytes on Lefty and
129,874,886,656 on Righty.

Run from a clean checkout of a9182ee on Godzilla with the pinned
compiler and staged paired checkpoint:

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 VYBFORGE_BENCH_HC_DEFER_NORM=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```

The clean repeat matched both frozen captures and all 1,280 output IDs.
The code median was 18.244 tokens/s.
The math median was 17.8328 tokens/s.

+

In the fourth profiled code round, projection and preparation

+

together took 13.293 ms on Lefty and 14.323 ms on Righty. The

+

prefetch-only trace measured 13.771 and 13.773 ms. The one

+

profiled round had a different collective wait distribution.

+

See the serving repeat for the end-to-end rate.
