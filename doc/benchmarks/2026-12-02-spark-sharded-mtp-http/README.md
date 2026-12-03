# Exact KDA sharding and two-row MTP on the Spark pair

Source commit 471c7e2. This run used native checkpoint MTP, the two-row
target verifier, parallel hyperconnection balancing, coalesced BF16
weights and direct EXL3 trellis extraction. KDA has 32 heads on each rank
with a rank-ordered reconstruction of the original output partials.
The numerical gate matched all 138 tensors on each rank byte for byte.
Every HTTP trace matched the corresponding 160 greedy token IDs.

| Workload | Accepted tokens/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Code run 1 | 4.58044 | 10825 | 376 | 403 |
| Code run 2 | 4.56216 | 10899 | 378 | 403 |
| Code run 3 | 4.55163 | 10918 | 377 | 408 |
| Math run 1 | 4.51397 | 15061 | 381 | 408 |
| Math run 2 | 4.51411 | 15095 | 382 | 406 |
| Math run 3 | 4.50803 | 15067 | 383 | 409 |
| Extended code | 4.64726 | 34639 | 388 | 416 |
| Extended math | 4.29415 | 37836 | 393 | 416 |

Each request emitted 160 tokens and counted the last 144 caller arrivals.
Both ranks completed request eight. The single-stream medians were
4.56216 code and 4.51397 math. CUDA device memory maxima are sampled.

Run from a clean checkout of 471c7e2 on Godzilla using the same EXL3
checkpoint and pinned Spark toolchain as the prior
[MTP HTTP receipt](../2026-12-02-spark-mtp-http/).

```bash
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
make -j2 -f native/Makefile VYB=/tmp/vyb-multiline-borrow/build/vyb-short-circuit glm53-ptx
export VYBFORGE_DEVICE_KDA_LAYOUT=head-sharded VYBFORGE_DEVICE_BF16_LAYOUT=coalesced
export VYBFORGE_DEVICE_EXL3_STAGE=paired-trellis VYBFORGE_DEVICE_HC_BALANCE=parallel
export TP_DEVICE_LOCK_WAIT=7200
bash scripts/device_gate_pair.sh sharded-mtp-reproduction /tmp/sharded-mtp-numerical
export VYBFORGE_DEVICE_HTTP=1 VYBFORGE_DEVICE_SPEC_MODE=mtp
export VYBFORGE_DEVICE_ARTIFACTS=/tmp/sharded-mtp-http-reproduction
bash scripts/device_pair.sh code 160 sharded-mtp-http-reproduction
```

Run the parity and report commands from the prior MTP receipt with
this output directory as the candidate. The release threshold remains
100 accepted tokens/s.
