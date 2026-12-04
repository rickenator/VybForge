# Four-row Modal draft replay

Source `ae0d1e3` computes four causal proposal rows with the six-layer
Modal checkpoint. All eight requests used the same verification round
counts as the original Modal graph. Both frozen numerical captures,
rollback, and all 1,280 caller token IDs matched.

| Workload | Accepted tokens/s |
| --- | ---: |
| Code, median of three | 18.3043 |
| Math, median of three | 17.2249 |
| Extended code | 18.8976 |
| Extended math | 16.8028 |

Peak sampled device use was 129,059,627,008 bytes on Lefty and
129,838,256,128 on Righty. Each rank completed all eight requests.

From clean source `ae0d1e3` on Godzilla:

```bash
base=doc/benchmarks/2026-12-03-spark-target-layout
bash "$base/stage-modal-draft.sh"
VYBFORGE_BENCH_DRAFT_PATH=/tmp/vybforge-modal-dflash-dae6d31/model.safetensors \
VYBFORGE_BENCH_DRAFT_REVISION=dae6d319510889a7f1ac5242d5b7fb2d5d95eb05 \
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
VYBFORGE_BENCH_MODAL_SHORT=1 \
  bash "$base/reproduce-verified.sh" RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```

The [numerical gate](gate/) and [caller records](http/) contain
checkpoint and result hashes, full output IDs, latency and memory.
