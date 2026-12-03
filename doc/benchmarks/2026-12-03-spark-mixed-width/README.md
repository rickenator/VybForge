# Four-row prefill and two-row decode on paired DGX Sparks

Clean source da28e6b9005de9fb294da7ef1342bb30c88eff9a ran the fixed
45-layer EXL3 benchmark on both Sparks. The two graph widths share the
loaded checkpoint, KDA ring and DSA cache. Mixed-width serving used
four rows for prefill and two rows for MTP verification.

The numerical gate interleaved two- and four-row windows and checked
rollbacks against the established capture. Both ranks matched all 138
tensors by byte comparison. The serving suite returned all 160 greedy
IDs for all eight requests. Medians were 9.64178 accepted tok/s on
code and 9.54464 on math. Fixed code first-token time was 3.50–3.54
seconds and math was 4.99–5.02 seconds, about 30% lower than with
[compact two-row prefill](../2026-12-03-spark-compact-kda/). Measured
decode throughput was slightly lower. The 100 tok/s gate remains unmet.

| Request | Prompt tokens | Accepted tok/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| code-1 | 60 | 9.64178 | 3523 | 175 | 200 |
| code-2 | 60 | 9.64307 | 3536 | 174 | 201 |
| code-3 | 60 | 9.60192 | 3503 | 177 | 196 |
| code-context-1 | 185 | 9.70743 | 11454 | 183 | 206 |
| math-1 | 82 | 9.54781 | 5022 | 179 | 203 |
| math-2 | 82 | 9.54464 | 5005 | 177 | 200 |
| math-3 | 82 | 9.52633 | 4987 | 179 | 202 |
| math-context-1 | 202 | 8.96359 | 12474 | 185 | 207 |

Build and set the same checkpoint, toolchain and model options as the
[shared overlap receipt](../2026-12-03-spark-early-shared/). Use these
gate and serving selectors:

```bash
VYBFORGE_DEVICE_GATE_MIXED=1 VYBFORGE_DEVICE_GATE_ROWS=4 VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
    bash scripts/device_gate_pair.sh mixed-width-reproduction /tmp/mixed-width-gate
export VYBFORGE_DEVICE_SPEC_MODE=mtp-mixed VYBFORGE_DEVICE_HTTP=1
VYBFORGE_DEVICE_ARTIFACTS=/tmp/mixed-width-http \
    bash scripts/device_pair.sh code 160 mixed-width-reproduction
```

The launcher receipts include flags, checkpoint hashes, timing events,
rank logs and per-rank memory peaks.
