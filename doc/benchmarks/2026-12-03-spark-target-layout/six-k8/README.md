# Six-row native DFlash verification with packed shortlist

Source `50bf85d` verifies up to five packed Inco DFlash proposals
with an exact six-row K8 target. The packed shortlist uses unsigned
ordering for score keys. The two frozen numerical captures, retained
prefix gate, and all 1,280 emitted IDs matched. The paired six-row
fixture median across both ranks and three trials was 169.54 ms.

| Workload | Accepted tokens/s | Verification rounds per request |
| --- | ---: | ---: |
| Code, median of three | 17.1776 | 47 |
| Math, median of three | 16.0285 | 49 |
| Extended code | 17.0535 | 45 |
| Extended math | 14.0997 | 55 |

The four-row phased KDA control used 55 code and 57 math rounds.
Six rows saved eight rounds per short request, and the added cost
of each wider window reduced end-to-end throughput. All eight
requests completed on both ranks. Peak sampled device use was
129,900,208,128 bytes on Lefty and 129,656,487,936 on Righty.

From a clean checkout of `50bf85d` on Godzilla:

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
VYBFORGE_BENCH_DFLASH_ROWS=6 \
VYBFORGE_BENCH_DFLASH_SELECTOR=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```

The [numerical gate](gate/) and [raw caller records](http/) include
checkpoint hashes, native token IDs, timing, and memory samples.
