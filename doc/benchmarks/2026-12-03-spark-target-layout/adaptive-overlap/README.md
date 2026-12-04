# Adaptive verification with overlapped draft context

Source `f9fecd0` combines two/four-row K8 replay, direct use of
the pinned verdict, and draft context projection on a separate
CUDA stream. Four-row windows start that projection beside the
verifier head. Two-row windows project after copying the accepted
narrow taps. CUDA events preserve the dependency before draft KV
commit.

| Workload | Accepted tokens/s |
| --- | ---: |
| Code, median of three | 19.8730 |
| Math, median of three | 19.1235 |
| Extended code | 18.5711 |
| Extended math | 16.5689 |

The mixed numerical gate replayed both widths with retained-prefix
rollback. Both 45-layer captures and all 1,280 emitted IDs matched.
Peak sampled device use was 129,520,668,672 bytes on Lefty and
129,573,220,352 on Righty. Both ranks finished all eight requests.

From clean source `f9fecd0` on Godzilla:

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_DFLASH_Q4_QUERY_OUTPUT=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
VYBFORGE_BENCH_KDA_PHASED=1 \
VYBFORGE_BENCH_DFLASH_ADAPTIVE=1 \
VYBFORGE_BENCH_DFLASH_CONTEXT_OVERLAP=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```
