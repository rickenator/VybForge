# DSpine2 on the paired short verifier

Source be7be73 passed both full 45-layer captures, mixed-width rollback,
and all 1,280 output IDs. Three fixed code and math requests each
emitted 160 tokens, with 144 arrivals per request measured after
warmup. Median accepted output rates were 18.0496 for code and
17.5889 for math. The control using the Inco draft ran at 19.9584
and 19.3081.

The DSpine2 backbone and its vocabulary projection used BF16 weights.
The two- and four-row target retained the pinned EXL3 checkpoint and
the same KDA, DSA, routed expert and vocabulary settings as the fast
target control.

Run on Godzilla with the pinned checkpoint, draft and toolchains
staged on both Sparks.

```bash
git switch --detach be7be73
VYBFORGE_BENCH_DRAFT_REVISION=2c0a63b99802d00a2f2786adb809b5e5abb47567 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_KDA_PHASED=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
VYBFORGE_BENCH_DFLASH_ADAPTIVE=1 \
VYBFORGE_BENCH_KDA_PREPARE_BATCH=1 \
VYBFORGE_BENCH_ROUTE_GROUP_PARALLEL=1 \
VYBFORGE_BENCH_DFLASH_CONTEXT_OVERLAP=1 \
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
    RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```

[Paired serving report](http/release-report.log) · [Numerical gate](gate/numeric-check.log)
