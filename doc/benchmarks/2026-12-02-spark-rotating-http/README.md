# Rotating-state paired DGX Spark HTTP benchmark

Source fee32fc0574f4cb65718863fd44f89f89daed0d7. Both DGX Sparks ran the
full 45-layer checkpoint with native MTP and exact greedy acceptance
on the GPU. The target uses rank-local KDA and DSA heads, a rotating
KDA state slot for prefix rollback, staged KDA beta, the two-row fused
EXL3 layout, staged and warp-local routing, and overlap between shared
and routed FFN. The EXL3 checkpoint and prompt inputs are unchanged
from the [previous repeated suite](../2026-12-02-spark-fused-reduce-http/).

| Workload | Accepted tokens/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Code run 1 | 8.96917 | 5341 | 189 | 213 |
| Code run 2 | 8.92968 | 5368 | 190 | 212 |
| Code run 3 | 8.91310 | 5393 | 189 | 216 |
| Extended code | 9.03785 | 17069 | 197 | 224 |
| Math run 1 | 8.85228 | 7388 | 192 | 217 |
| Math run 2 | 8.84684 | 7377 | 192 | 218 |
| Math run 3 | 8.84521 | 7405 | 192 | 218 |
| Extended math | 8.34299 | 18658 | 199 | 223 |

The full numerical gate matched 138 tensors per rank byte for byte.
Both ranks passed all three shorter rollback prefixes. Both completed
all eight requests and each output sequence matched all 160 greedy
IDs. Timing counts only the last 144 emitted tokens per request.
The replayable release verifier keeps the 100 accepted tok/s threshold.

```bash
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
make -j3 -f native/Makefile VYB=/tmp/vyb-multiline-borrow/build/vyb-short-circuit glm53-ptx
export VYBFORGE_DEVICE_BF16_LAYOUT=coalesced VYBFORGE_DEVICE_EXL3_STAGE=paired-fused-reduce
export VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded VYBFORGE_DEVICE_DSA_LAYOUT=head-sharded
export VYBFORGE_DEVICE_KDA_BETA_STAGE=1 VYBFORGE_DEVICE_KDA_ROTATE=1
export VYBFORGE_DEVICE_HC_BALANCE=parallel VYBFORGE_DEVICE_SHARED_OVERLAP=1
export VYBFORGE_DEVICE_ROUTER_STAGE=1 VYBFORGE_DEVICE_ROUTER_WARPS=1
export VYBFORGE_DEVICE_LOAD_PIPELINE=1 TP_DEVICE_LOCK_WAIT=7200
VYBFORGE_DEVICE_GATE_ROWS=4 VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
    bash scripts/device_gate_pair.sh rotating-gate-reproduction /tmp/rotating-gate
export VYBFORGE_DEVICE_HTTP=1 VYBFORGE_DEVICE_SPEC_MODE=mtp VYBFORGE_DEVICE_MTP_VERIFY_GPU=1
export VYBFORGE_DEVICE_ARTIFACTS=/tmp/rotating-http
bash scripts/device_pair.sh code 160 rotating-http-reproduction
```

Use the same [caller parity and report commands](../2026-12-02-spark-mtp-http/)
with this candidate directory. Raw paired logs and all emitted tokens
are in this receipt. `memory-peaks.log` records peak process RSS and the
maximum sampled device-wide CUDA use on each Spark.
