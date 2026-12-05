# Exact routed scores with a bounded shortlist

The candidate uses an FP32 pass to form a conservative interval for
each expert score. The cutoff is the eighth-largest lower bound.
Each expert that can reach that cutoff is evaluated by the original
ordered FP64 dot. Ranking, tie breaks and selected expert weights use
only those exact scores.

For each score, the approximate dot accumulates at most 256 products
per lane and reduces 16 lanes in four pairwise steps. It also reduces
the absolute product magnitudes. For finite FP32 products and
reductions, the standard rounding bound from input conversion,
products and both reductions is below 0.0001 times one plus the
computed absolute sum. This also covers the reference FP64 sums and
the absolute contribution from FP32 underflow.

The clamped logistic function has slope at most one quarter. The
router degree-eight exponential polynomial has absolute logistic error
well below the additional 0.0000001 score allowance. Its reduced
argument has magnitude at most half the natural logarithm of two.
The bias guard bounds FP64 addition rounding. Exceptional intervals
keep the expert eligible for exact calculation.

When more than 32 experts qualify, the GPU computes all 288 original
dots. Unselected logits never contribute to expert normalization.
The graph retains the existing resident routing and weight layout.

```bash
VYBFORGE_BENCH_ORACLE_ROUTER_INTERVAL=1 VYBFORGE_BENCH_ORACLE_NUMERIC_GATE=1 \
    bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verifier-oracle.sh \
    RUN_TAG code
```
