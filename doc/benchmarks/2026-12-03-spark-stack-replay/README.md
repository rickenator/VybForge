# Full-stack CUDA replay on paired DGX Sparks

Both suites used clean source dc3738518ac3f955da9335afb9c0160e73faae73, native MTP,
four-row prefill and two-row verification. Compact KDA weights and both
attention projection overlaps were enabled. The replay captures native
CUDA and NCCL work in one target graph per width. The control enqueues
the corresponding layer graphs individually.

The composed numerical gate matched all 138 tensors on each rank and
passed mixed-width rollback. All 16 HTTP responses matched all 160
greedy token IDs. Medians were **10.07630** code and **9.97368** math
with full replay, and **10.10100** code and **9.98752** math in the
matched control. Both suites remain below the 100 accepted tok/s
release requirement.

| Mode | Request | Prompt tokens | Accepted tok/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| control | code-1 | 60 | 10.1031 | 3417 | 169 | 185 |
| control | code-2 | 60 | 10.101 | 3395 | 169 | 185 |
| control | code-3 | 60 | 10.0735 | 3432 | 169 | 185 |
| control | code-context-1 | 185 | 10.1559 | 11117 | 176 | 193 |
| control | math-1 | 82 | 9.99306 | 4851 | 171 | 186 |
| control | math-2 | 82 | 9.95369 | 4860 | 171 | 189 |
| control | math-3 | 82 | 9.98752 | 4857 | 171 | 186 |
| control | math-context-1 | 202 | 9.38661 | 12140 | 179 | 193 |
| replay | code-1 | 60 | 10.1003 | 3427 | 169 | 186 |
| replay | code-2 | 60 | 10.0664 | 3446 | 169 | 185 |
| replay | code-3 | 60 | 10.0763 | 3441 | 169 | 188 |
| replay | code-context-1 | 185 | 10.153 | 11160 | 176 | 194 |
| replay | math-1 | 82 | 9.98613 | 4850 | 171 | 192 |
| replay | math-2 | 82 | 9.95438 | 4879 | 171 | 192 |
| replay | math-3 | 82 | 9.97368 | 4883 | 171 | 188 |
| replay | math-context-1 | 202 | 9.39335 | 12178 | 179 | 195 |

The aligned replay capture spanned 173.41 ms per rank. GPU activity
gaps totaled about 1.4 ms. For comparison, the earlier compact KDA
capture spanned 170.40 ms with 2.69–2.77 ms in GPU activity gaps.
The earlier capture predates the combined attention overlap, so the
HTTP control above is the matched comparison for replay.

Build with the [mixed-width commands](../2026-12-03-spark-mixed-width/),
set `VYBFORGE_DEVICE_KDA_PACKED=1`, `VYBFORGE_DEVICE_KDA_OVERLAP=1`
and `VYBFORGE_DEVICE_DSA_OVERLAP=1`. Set
`VYBFORGE_DEVICE_STACK_REPLAY=1` for replay and `0` for the control.

## Draft runner-up coverage

The separate four-row diagnostic captured draft logits and verified
the first and second choices against target predictions at reachable
depths. Both CLI requests matched all 160 greedy token IDs. These
runs include diagnostic work and are excluded from the speed suite.

| Workload | Depth | Reachable proposals | Top choice matches | Runner-up matches |
| --- | ---: | ---: | ---: | ---: |
| code | 1 | 60 | 47 | 6 |
| code | 2 | 47 | 32 | 8 |
| code | 3 | 32 | 19 | 2 |
| math | 1 | 60 | 45 | 6 |
| math | 2 | 44 | 32 | 4 |
| math | 3 | 32 | 22 | 3 |

With a first-depth logit gap at most one, the top choice matched 4 of
13 reachable coding proposals and 7 of 17 math proposals. The
runner-up added 4 and 5 matches respectively. The two samples are
too small to extrapolate a production policy. The linked handoff and
KDA probes exercised greedy branch selection and exact parent state on
both Sparks.
