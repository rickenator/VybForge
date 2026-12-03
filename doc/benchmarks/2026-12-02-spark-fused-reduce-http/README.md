# Fused EXL3 reduction paired HTTP result

Source bb73a49ece5718dff14fd23bb2384f70b51fd22e. Lefty and Righty ran
the same EXL3 checkpoint with native VybForge inference. The setup
kept KDA and DSA heads rank-local, applied exact parallel Sinkhorn,
and used the EXL3 kernel that reduces its splits within the GPU
block. The [CLI pilot](../2026-12-02-spark-fused-reduce-pilot/) records
the complete scalar numerical gate for the same source and layout.

| Workload | Accepted tokens/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Code run 1 | 7.51017 | 6589 | 227 | 245 |
| Code run 2 | 7.51370 | 6517 | 228 | 245 |
| Code run 3 | 7.51056 | 6522 | 229 | 246 |
| Extended code | 7.62147 | 20655 | 236 | 254 |
| Math run 1 | 7.44802 | 8959 | 231 | 248 |
| Math run 2 | 7.42230 | 8954 | 232 | 247 |
| Math run 3 | 7.41809 | 8998 | 232 | 248 |
| Extended math | 7.04467 | 22498 | 238 | 257 |

All eight requests emitted 160 tokens, matched greedy token for
token, and completed on both ranks. The release report counts the
last 144 caller arrivals per request and retains the 100 tok/s
predicate. The sampled memory maxima and process RSS peaks are in
`memory-peaks.log`.

Use the same clean build and numerical gate as the paired CLI pilot.
Run the same executable and kernel bundle with:

```bash
export VYBFORGE_DEVICE_HTTP=1 VYBFORGE_DEVICE_SPEC_MODE=mtp
export VYBFORGE_DEVICE_ARTIFACTS=/tmp/fused-reduce-http-reproduction
bash scripts/device_pair.sh code 160 fused-reduce-http-reproduction
```

The [first paired MTP report](../2026-12-02-spark-mtp-http/) gives
the exact verifier commands. Set its candidate directory to the
new artifact directory.
