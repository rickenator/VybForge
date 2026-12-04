# Overlapping draft context projection with verification

Source `b63ee60` starts a row-local projection on a second CUDA
stream after the last target layer records its tap dependency.
The target vocabulary projection and greedy verifier run on the
compute stream. The draft KV cache waits for both projection
completion and the accepted-prefix verdict before writing any row.

| Workload | Accepted tokens/s |
| --- | ---: |
| Code, median of three | 19.2952 |
| Math, median of three | 18.9150 |
| Extended code | 18.7354 |
| Extended math | 16.9871 |

Both frozen 45-layer numerical captures and 1,280 caller IDs matched.
Both ranks finished eight requests. Peak sampled device use was
129,903,316,992 bytes on Lefty and 129,231,585,280 on Righty.

From clean source `b63ee60` on Godzilla:

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_DFLASH_Q4_QUERY_OUTPUT=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
VYBFORGE_BENCH_KDA_PHASED=1 \
VYBFORGE_BENCH_DFLASH_CONTEXT_OVERLAP=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```
