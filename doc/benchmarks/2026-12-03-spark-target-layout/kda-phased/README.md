# Parallel FP64 recurrent-state updates

Source `a408745` uses the full CUDA thread block to decay and
update the state panel. The original warp still accumulates each
key and query reduction in sequence order. Both 45-layer numerical
captures matched byte for byte. Retained-prefix rollback and the
tree capture passed. All 1,280 output IDs matched greedy.

| Workload | Accepted tokens/s |
| --- | ---: |
| Code, median of three | 19.1108 |
| Math, median of three | 18.8162 |
| Extended code | 18.6964 |
| Extended math | 16.8994 |

Both ranks completed all eight 160-token requests with 144 timed
arrivals each. Sampled device memory peaked at 128,881,020,928 bytes
on Lefty and 129,496,190,976 on Righty. The paired four-row fixture
median was 129.990 ms, compared with 131.845 ms in the recent
packed-draft projection control. Their fixture timing ranges overlap.

From a clean checkout of `a408745` on Godzilla:

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
VYBFORGE_BENCH_DFLASH_Q4_QUERY_OUTPUT=1 \
VYBFORGE_BENCH_KDA_PHASED=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```
