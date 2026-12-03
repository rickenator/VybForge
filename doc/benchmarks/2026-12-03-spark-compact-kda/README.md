# Lossless KDA weight packing on paired Sparks

Clean source 5cac46261725a2bf54e394040cf0ffb32970b713 ran the pinned 45-layer checkpoint and
native two-row MTP on Lefty and Righty. Each rank matched the reference
capture byte for byte and passed the one-row rollback gate. All eight
requests matched all 160 greedy token IDs and both servers completed
the suite. Code reached a median of **9.77530** accepted tok/s and math
reached **9.65989**. The target remains 100 accepted tok/s.

| Request | Prompt tokens | Accepted tok/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| code-1 | 60 | 9.80926 | 5019 | 173 | 197 |
| code-2 | 60 | 9.7753 | 5020 | 173 | 199 |
| code-3 | 60 | 9.76867 | 5046 | 173 | 201 |
| code-context-1 | 185 | 9.87316 | 16034 | 179 | 209 |
| math-1 | 82 | 9.67677 | 6927 | 175 | 203 |
| math-2 | 82 | 9.65147 | 6950 | 175 | 204 |
| math-3 | 82 | 9.65989 | 6996 | 176 | 203 |
| math-context-1 | 202 | 9.09665 | 17550 | 183 | 214 |

Rank-local KDA query, key and value BF16 matrices originally used
3,422,552,064 bytes per rank. After lossless packing, Lefty allocated
2,643,729,728 bytes and Righty allocated 2,642,420,608 bytes for those
same weights. The kernel reconstructs the BF16 words before the exact
original FP32 multiplication and accumulation order. Raw tiles preserve
exponents and payloads outside the packed range.

The aligned two-row CUDA capture spanned 170.40 ms on each rank after
the profiler rendezvous. Exclusive BF16 and FFN work was 55.38–55.95
ms. Routed EXL3 was 31.58–32.14 ms. BF16 and FFN overlapped routing for
about 14 ms. The draft and target vocabulary kernels each took about
3 ms. The profiler captured a round that rejected its single proposal
and emitted one token. The exact stored bytes and route descriptor
counts are available. Both nodes rejected hardware DRAM counter
access with `ERR_NVGPUCTRPERM`, so those counts do not measure
physical DRAM transactions.

Reproduce using the [shared expert overlap commands](../2026-12-03-spark-early-shared/)
and the clean source above. Add these options to the paired gate and
two-row HTTP trial:

```bash
export VYBFORGE_DEVICE_KDA_PACKED=1
VYBFORGE_DEVICE_GATE_ROWS=2 VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
    bash scripts/device_gate_pair.sh compact-kda-reproduction /tmp/compact-kda-gate
export VYBFORGE_DEVICE_HTTP=1 VYBFORGE_DEVICE_SPEC_MODE=mtp
VYBFORGE_DEVICE_ARTIFACTS=/tmp/compact-kda-http \
    bash scripts/device_pair.sh code 160 compact-kda-reproduction
```

The raw per-run observations and sampled CUDA memory are in
[the serving records](serving/). The large artifact manifest identifies
the original capture files on Godzilla.
