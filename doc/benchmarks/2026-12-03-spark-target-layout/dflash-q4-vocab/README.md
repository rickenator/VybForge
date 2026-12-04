# Packed DFlash proposal vocabulary

The paired native source at 6d2b1d4 loaded the full 45-layer EXL3 target
and matched the frozen numerical captures on both ranks. Each of the
eight serving requests emitted 160 tokens, all equal to cached greedy
receipts. Each short run times its final 144 tokens.

| Workload | Observed tokens/s | Time to first token |
| --- | ---: | ---: |
| Code median | 17.9574 | 2.058–2.069 s |
| Math median | 17.5204 | 2.903–2.914 s |
| Long code | 17.7144 | 6.578 s |
| Long math | 16.7461 | 7.172 s |

The proposal head compresses only its local vocabulary weights and
projects three candidate rows with one packed scan. The exact target
uses its existing BF16 vocabulary and emits only verified tokens.
Sampled device peaks were 129,408,315,392 bytes on Lefty and
129,590,767,616 bytes on Righty. The release report includes each run,
caller gaps, and the 100 tokens/s threshold.

Reproduce from a clean checkout of 6d2b1d4 on Godzilla.

```bash
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```

The independent clean repeat of the same source reached 17.8904 tokens/s
on code and 17.5055 on math. Both captures matched again, and every
emitted token across all eight requests matched the same greedy receipts.
See the repeat directories for raw arrivals and rank memory samples.
