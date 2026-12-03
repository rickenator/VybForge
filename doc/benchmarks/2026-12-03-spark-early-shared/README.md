# Shared-expert overlap and verification width on paired Sparks

Both benchmark suites used clean builds of source
596bac2820d2e590266689eb323c1a3706bf2a9a, the same pinned checkpoint as
the [packed head benchmark](../2026-12-03-spark-packed-head-http/),
and native MTP. The shared expert starts as soon as normalized
activations are ready and overlaps router projection. The paired
45-layer gate matched all 138 capture tensors and passed all three
rollback lengths. Both ranks completed all eight requests at each
width. Every response matched all 160 greedy token IDs.

With two-row verification the code and math medians were **9.70481**
and **9.60448** accepted tok/s. With four-row verification they were
**9.40255** and **9.73894**. Four rows lowered TTFT for every prompt
in this suite. It also increased the decode p95 arrival gap. A p50
of zero records multiple verified tokens emitted in the same
millisecond. The 100 accepted tok/s release threshold remains unmet.

| Width | Request | Prompt tokens | Accepted tok/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | code-1 | 60 | 9.73039 | 5072 | 174 | 198 |
| 2 | code-2 | 60 | 9.70481 | 5085 | 175 | 197 |
| 2 | code-3 | 60 | 9.66184 | 5123 | 176 | 203 |
| 2 | code-context-1 | 185 | 9.76205 | 16235 | 182 | 206 |
| 2 | math-1 | 82 | 9.60064 | 7099 | 177 | 200 |
| 2 | math-2 | 82 | 9.60448 | 7019 | 177 | 205 |
| 2 | math-3 | 82 | 9.6064 | 6984 | 177 | 203 |
| 2 | math-context-1 | 202 | 9.00676 | 17709 | 184 | 210 |
| 4 | code-1 | 60 | 9.39702 | 3541 | 0 | 281 |
| 4 | code-2 | 60 | 9.40255 | 3527 | 0 | 283 |
| 4 | code-3 | 60 | 9.40746 | 3490 | 0 | 282 |
| 4 | code-context-1 | 185 | 9.95919 | 11411 | 0 | 300 |
| 4 | math-1 | 82 | 9.73565 | 5015 | 0 | 288 |
| 4 | math-2 | 82 | 9.73894 | 5011 | 0 | 290 |
| 4 | math-3 | 82 | 9.80192 | 4995 | 0 | 282 |
| 4 | math-context-1 | 202 | 8.86154 | 12516 | 0 | 296 |

Use source 596bac2 and the
[packed head build and run commands](../2026-12-03-spark-packed-head-http/).
The serving mode is `VYBFORGE_DEVICE_SPEC_MODE=mtp` for two rows and
`VYBFORGE_DEVICE_SPEC_MODE=mtp-four` for four rows. Use distinct
artifact directories. Each contains per-run logs, emitted token IDs,
greedy parity, release verifier output and the per-rank memory peaks.

The adjacent kernel probes are separate from the caller runs.
The lossless BF16 codec preserved 65,536 split values exactly on each
rank and reduced the checkpoint shard from 33.55 MB to about 25.90 MB.
Lefty timings overlapped its baseline. Righty took 0.123–0.130 ms
against 0.162–0.170 ms for the uncompressed control. The 32-thread
BF16 experiment gave no speedup. The paired router projection
verified every logit and ran close to the existing staged router.
The column-local and rolling-word EXL3 variants both passed
the routed residual comparison. Their timings overlap the checkpoint
layout control, with the rolling-word probe showing the larger
possible improvement.
