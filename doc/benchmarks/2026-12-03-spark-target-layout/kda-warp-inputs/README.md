# KDA warp-input sharing

The recurrence loads query, key and decay in lanes and broadcasts each
operand within its warp. Each output keeps the original sequence of
FP64 updates. Both 45-layer captures and tree rollback passed. All
eight 160-token requests matched the frozen greedy outputs.

The medians were 17.7844 tokens/s on code and 17.4039 on math. The
longer code and math requests reached 17.6861 and 16.6957. Keep the
packed DFlash baseline for serving.

From a checkout of 713b647, with the pinned toolchain and pair staged,
run the same suite with the opt-in kernel.

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 VYBFORGE_BENCH_KDA_WARP_INPUTS=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  device-kda-warp-input-v1 vocab-panel-exl-pipeline-hc-dot4a
```
