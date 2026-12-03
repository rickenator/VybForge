# Paired Spark checkpoint startup and shared expert exchange

The frozen GLM-5.3 Flash inputs and Spark toolchain match the
[rotating-state HTTP suite](../2026-12-02-spark-rotating-http/). The startup
gate and aligned CUDA trace ran at 9605f7d. The shared expert exchange gate
ran at 76ab142. The exchange HTTP run also used
76ab142. All were clean detached builds.

| Rank | Generic plan (s) | Streaming plan (s) | Streaming stack startup (s) |
| --- | ---: | ---: | ---: |
| Lefty | 105.067 | 1.375 | 90.244 |
| Righty | 138.916 | 1.292 | 57.256 |

Both Sparks scanned all 83 shards with the streaming parser. Both gates
matched all 138 tensors byte for byte on each rank and passed all three
shortened four-row rollback prefixes. The generic plan timings came from
an earlier run with the coalesced loader. The new stack startup still
varies with the time spent reading and transferring expert weights.

The aligned capture covers one real two-row speculative round. After
excluding the explicit profiler rendezvous, it spans 193.12 ms on each
rank. The longest exclusive GPU intervals on Lefty and Righty were BF16
and FFN (61.10 and 57.51 ms), routed EXL3 (19.74 and 18.23 ms),
hyperconnections (19.18 and 18.77 ms), and KDA (18.26 and 18.48 ms). BF16
and routed EXL3 also overlapped for 22.72 and 21.90 ms. GPU activity
gaps totaled 2.45 and 2.40 ms. This captures one round and durations
vary with tokens and context. See [trace output](critical-path.log).

The shared expert exchange combines the routed FP64 output with four
shared BF16 projection FP32 partials from each rank. Its four-row gate
averaged 226.8–232.1 ms per window across the three trials, compared with
228.2–234.6 ms with replicated shared weights. The separate paired-column
BF16 probe matched its FP32 partials at one and two rows but ran slower
than the existing kernel in both cases.

## Repeated serving benchmark at 76ab142

All eight requests returned the same 160 token IDs as paired greedy.
Both ranks finished all eight requests. The timed interval includes
drafting, verification, synchronization and HTTP emission of the last
144 accepted tokens per request. Medians were **9.16322** on code and
**9.09895** on math. The 100 tok/s release gate remains unmet.

| Request | Accepted tok/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| code 1 | 9.22013 | 5224 | 184 | 203 |
| code 2 | 9.16322 | 5219 | 185 | 204 |
| code 3 | 9.1446 | 5224 | 186 | 205 |
| math 1 | 9.09895 | 7192 | 187 | 207 |
| math 2 | 9.1047 | 7197 | 187 | 205 |
| math 3 | 9.07887 | 7193 | 187 | 208 |
| code-context 1 | 9.29272 | 16564 | 192 | 210 |
| math-context 1 | 8.575 | 18117 | 194 | 217 |

The [raw records](exchange-http/) include every emitted token, rank
logs, per-run timings and both memory peaks. The separate
[packed vocabulary probe](packed-head-probe/) preserved every logit
and the selected IDs for 77,440 vocabulary entries per rank, with
one and two input rows. Its ABBA timings dropped from 6.07–6.60 ms
to 2.97–3.31 ms in the isolated projection and pick test.


Use the build and environment from the
[rotating-state receipt](../2026-12-02-spark-rotating-http/), then run
the gated path from each source commit:

```bash
export VYBFORGE_DEVICE_FAST_PLAN=1
VYBFORGE_DEVICE_GATE_ROWS=4 VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
    bash scripts/device_gate_pair.sh scanner-reproduction /tmp/scanner-gate

# Run at 76ab142 with the same base options.
VYBFORGE_DEVICE_SHARED_SHARDS=1 VYBFORGE_DEVICE_GATE_ROWS=4 \
    VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
    bash scripts/device_gate_pair.sh exchange-reproduction /tmp/exchange-gate

# Run at 76ab142 after its gate with the same base options.
export VYBFORGE_DEVICE_SHARED_SHARDS=1 VYBFORGE_DEVICE_HTTP=1
export VYBFORGE_DEVICE_SPEC_MODE=mtp VYBFORGE_DEVICE_MTP_VERIFY_GPU=1
VYBFORGE_DEVICE_ARTIFACTS=/tmp/exchange-http \
    bash scripts/device_pair.sh code 160 exchange-http-reproduction
unset VYBFORGE_DEVICE_SHARED_SHARDS VYBFORGE_DEVICE_HTTP

# Run at 9605f7d with the same base options.
VYBFORGE_DEVICE_ARTIFACTS=/tmp/aligned-trace VYBFORGE_DEVICE_NSYS=1 \
    VYBFORGE_DEVICE_MTP_VERIFY_GPU=1 VYBFORGE_DEVICE_ROUTE_TRAFFIC=1 \
    VYBFORGE_DEVICE_SPEC_MODE=mtp bash scripts/device_pair.sh code 48 aligned-reproduction
```

Export the paired reports to SQLite on the Sparks with
`nsys export --type sqlite` and pass both files to `account_trace.py`.
The hash manifest identifies the full captures and original Nsight data
under `artifacts/tp2/native-diagnostics-20261201` on Godzilla.
