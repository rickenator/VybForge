# Adaptive paired serving with fused KDA preparation

On Lefty and Righty, source 7bf6d87 emitted 1,280 token IDs matching
native greedy. The full 45-layer captures and mixed-width rollback
passed on both ranks.

| Workload | Prompt tokens | Trials | Measured tokens per trial | Accepted tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Code | 60 | 3 | 144 | 19.9584 median |
| Math | 82 | 3 | 144 | 19.3081 median |
| Extended code | 185 | 1 | 144 | 18.7451 |
| Extended math | 202 | 1 | 144 | 16.7734 |

Peak sampled memory was 128,911,294,464 bytes on Lefty and
129,894,019,072 on Righty. See the serving report and arrival receipts
for time to first token, percentile gaps and individual trial rates.

Run from a clean checkout on Godzilla with the pinned toolchains
and the same checkpoint files on both Sparks.

```bash
git switch --detach 7bf6d87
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
    RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```

[Serving report](http/release-report.log) · [Numerical checks](gate/numeric-check.log)
