# Eight-strip EXL3 paired HTTP result

The clean bb73a49ece5718dff14fd23bb2384f70b51fd22e build used the
same checkpoint, prompts and greedy references as the preceding
[paired MTP suite](../2026-12-02-spark-sharded-mtp-http/). The new
variant includes sharded KDA and DSA, the eight-strip fused EXL3 dot
product, parallel hyperconnection balancing and the pipelined loader.

| Workload | Accepted tokens/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Code run 1 | 6.53180 | 7558 | 263 | 281 |
| Code run 2 | 6.52115 | 7560 | 265 | 284 |
| Code run 3 | 6.50318 | 7587 | 266 | 282 |
| Extended code | 6.66667 | 23955 | 272 | 289 |
| Math run 1 | 6.45248 | 10431 | 265 | 286 |
| Math run 2 | 6.46088 | 10435 | 266 | 286 |
| Math run 3 | 6.44641 | 10415 | 267 | 290 |
| Extended math | 6.15595 | 26043 | 274 | 291 |

All requests emitted 160 tokens and timing used the last 144.
Every token ID matched the paired greedy result. Both ranks
completed request eight. The scalar and four-row 45-layer
numerical gates matched the recorded captures byte for byte,
including the shorter-prefix rollback cases. The 100 tok/s
release predicate still fails.

Use the build and pinned toolchains from the
[paired fused reduction pilot](../2026-12-02-spark-fused-reduce-pilot/)
at the same source commit. Select the eight-strip variant as follows:

```bash
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
make -j2 -f native/Makefile VYB=/tmp/vyb-multiline-borrow/build/vyb-short-circuit glm53-ptx
export VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded VYBFORGE_DEVICE_DSA_LAYOUT=head-sharded
export VYBFORGE_DEVICE_BF16_LAYOUT=coalesced VYBFORGE_DEVICE_EXL3_STAGE=paired-fused-wide
export VYBFORGE_DEVICE_HC_BALANCE=parallel VYBFORGE_DEVICE_LOAD_PIPELINE=1 TP_DEVICE_LOCK_WAIT=7200
bash scripts/device_gate_pair.sh fused-wide-reproduction /tmp/fused-wide-scalar
VYBFORGE_DEVICE_GATE_ROWS=4 VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
    bash scripts/device_gate_pair.sh fused-wide-rollback-reproduction /tmp/fused-wide-window
export VYBFORGE_DEVICE_HTTP=1 VYBFORGE_DEVICE_SPEC_MODE=mtp
export VYBFORGE_DEVICE_ARTIFACTS=/tmp/fused-wide-http
bash scripts/device_pair.sh code 160 fused-wide-http-reproduction
```

The parity and report commands in the preceding MTP suite apply to the
new candidate receipt directory. The published logs include the source
stamp, bundle and kernel checksums, both ranks, all caller events and
the per-request token comparisons.
