# Eight-row K8 target with the Modal draft

Source `cf54aa5` partitions each 256-thread BF16 projection block
into two groups of four rows. Both full 45-layer captures and
retained-prefix rollback passed. The paired eight-row target
fixture median was 199.047 ms over six rank timings.

| Workload | Accepted tokens/s | Verification rounds |
| --- | ---: | ---: |
| Code, median of three | 15.5794 | 45 |
| Math, median of three | 14.4491 | 47 |
| Extended code | 16.0625 | 40 |
| Extended math | 12.5054 | 52 |

All 1,280 emitted native tokens matched greedy. Both ranks finished
the eight requests of 160 tokens with 144 measured arrivals each.
The shorter requests averaged 3.53 and 3.38 emitted tokens per
verification pass after the prefill token. This was too little
additional acceptance to cover the cost of the wider target pass.
Sampled CUDA memory peaked at 129,850,544,128 bytes on Lefty and
129,885,560,832 on Righty.

From a clean checkout of `cf54aa5` on Godzilla:

```bash
base=doc/benchmarks/2026-12-03-spark-target-layout
bash "$base/stage-modal-draft.sh"
VYBFORGE_BENCH_DRAFT_PATH=/tmp/vybforge-modal-dflash-dae6d31/model.safetensors \
VYBFORGE_BENCH_DRAFT_REVISION=dae6d319510889a7f1ac5242d5b7fb2d5d95eb05 \
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_DFLASH_ROWS=8 \
VYBFORGE_BENCH_TARGET_K8=1 \
  bash "$base/reproduce-verified.sh" RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```
