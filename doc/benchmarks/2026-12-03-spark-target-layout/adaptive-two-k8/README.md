# Adaptive two- and four-row native verification

Source `6862187` shares the same target layout and packed draft
vocabulary across both widths. A first-position rejection triggers
one narrower window. The 45-layer gate exercised both shapes and
retained-prefix rollback. Both frozen captures and every one of the
1,280 emitted token IDs matched the native greedy reference.

| Workload | Accepted tokens/s | Two-row windows per request |
| --- | ---: | ---: |
| Code, median of three | 19.7558 | 8 |
| Math, median of three | 19.0375 | 9 |
| Extended code | 18.4568 | 8 |
| Extended math | 16.5498 | 14 |

Both ranks completed all eight requests with 144 measured arrivals
each. Peak sampled device use was 129,834,938,368 bytes on Lefty and
129,304,301,568 on Righty. The extended rates were below the
head-local KDA control.

From clean source `6862187` on Godzilla:

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_DFLASH_Q4_QUERY_OUTPUT=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
VYBFORGE_BENCH_KDA_PHASED=1 \
VYBFORGE_BENCH_DFLASH_ADAPTIVE=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```

The [gate](gate/) and [caller records](http/) include full token
sequences, timing and peak sampled memory.
