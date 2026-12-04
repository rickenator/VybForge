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
