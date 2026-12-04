# Six-layer Modal draft on the paired Sparks

Source `a03f234` runs the six-layer causal draft with the pinned
45-layer EXL3 target. The proposal MLP and vocabulary use the same
packed formats as the corresponding Inco experiment. Both full
target captures and rollback passed. Both ranks completed eight
requests, and all 1,280 emitted IDs matched native greedy.

| Workload | Accepted tokens/s | Verification rounds |
| --- | ---: | ---: |
| Code, median of three | 18.0882 | 57 |
| Math, median of three | 17.1103 | 60 |
| Extended code | 18.7769 | 54 |
| Extended math | 16.7053 | 60 |

Each request emitted 160 tokens with 144 measured arrivals. Peak
sampled CUDA memory was 129,260,060,672 bytes on Lefty and
129,779,421,184 on Righty.

The target uses the same four-row K8 layout as the Inco control.
Retain Inco for short workloads. The Modal test gave the higher
throughput on extended code.

From a clean checkout of `a03f234` on Godzilla:

```bash
base=doc/benchmarks/2026-12-03-spark-target-layout
bash "$base/stage-modal-draft.sh"
VYBFORGE_BENCH_DRAFT_PATH=/tmp/vybforge-modal-dflash-dae6d31/model.safetensors \
VYBFORGE_BENCH_DRAFT_REVISION=dae6d319510889a7f1ac5242d5b7fb2d5d95eb05 \
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
  bash "$base/reproduce-verified.sh" RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```
