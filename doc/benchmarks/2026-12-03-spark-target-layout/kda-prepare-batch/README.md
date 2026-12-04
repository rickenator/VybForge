# Head-local KDA preparation

Source `4e8495b` prepares all causal rows for a KDA head inside
one CUDA block. A barrier preserves the ordering of the convolution
history before the next row reads it. Both 45-layer numerical captures,
tree rollback, and all 1,280 caller token IDs matched.

| Workload | Accepted tokens/s |
| --- | ---: |
| Code, median of three | 19.2488 |
| Math, median of three | 18.8014 |
| Extended code | 18.6432 |
| Extended math | 16.9972 |

Each rank completed all eight requests. Peak sampled device memory
use was 129,545,039,872 bytes on Lefty and 129,363,263,488 on Righty.
The 129.625 ms four-row fixture median and the 129.990 ms phased
control had overlapping trial ranges.

From clean source `4e8495b` on Godzilla:

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_DFLASH_Q4_QUERY_OUTPUT=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
VYBFORGE_BENCH_KDA_PHASED=1 \
VYBFORGE_BENCH_KDA_PREPARE_BATCH=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```

The [gate](gate/) and [caller records](http/) include numerical
hashes, exact token IDs, per-run latency and memory samples.
