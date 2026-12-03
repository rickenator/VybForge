# Packed vocabulary projection on paired DGX Sparks

A clean detached build of 55f04df3e644db389d9d84499c5fde183d6ca253 ran
the pinned 45-layer EXL3 model on Lefty and Righty. The Vyb serving graph
used the packed scalar and two-row vocabulary kernels, native MTP, and
the [shared expert exchange](../2026-12-03-spark-startup-and-exchange/).
Each request emitted 160 tokens, with the last 144 in the timed interval.
Both servers completed all eight requests. Every token matched the
published paired greedy reference, and the 45-layer captures and all
three rollback prefixes passed.

| Request | Prompt tokens | Accepted tok/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| code-1 | 60 | 9.51751 | 5193 | 178 | 200 |
| code-2 | 60 | 9.52255 | 5217 | 179 | 202 |
| code-3 | 60 | 9.52507 | 5182 | 178 | 202 |
| code-context-1 | 185 | 9.6064 | 16481 | 185 | 209 |
| math-1 | 82 | 9.43458 | 7141 | 180 | 202 |
| math-2 | 82 | 9.47555 | 7177 | 180 | 202 |
| math-3 | 82 | 9.4631 | 7127 | 180 | 204 |
| math-context-1 | 202 | 8.89383 | 18026 | 187 | 210 |

Medians were **9.52255** on code and **9.46310** on math. The 100 accepted
tok/s release threshold is still unmet. The raw caller events and both
rank logs record the exact outputs, timing and every memory sample.
`memory-peaks.log` summarizes peak process RSS and maximum sampled
device-wide memory use per Spark.

Use source 55f04df and the
[previous exchange gate and serving commands](../2026-12-03-spark-startup-and-exchange/),
with this additional flag before the serving launcher:

```bash
export VYBFORGE_DEVICE_HEAD_PACKED=1
```

Use the [Vyb benchmark verifier](../2026-12-02-spark-mtp-http/) with the
same greedy reference and this run directory as the speculative input.
