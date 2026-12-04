# Skip padded projections during wide verification

Source `65d48d8` combines the adaptive K8 thread block with live-prefix
hyperconnection and DSA projection. Lefty and Righty matched the two frozen
45-layer numerical files. Changing-width rollback also passed.

| Active rows | Adaptive K8 control | Combined projection changes |
| ---: | ---: | ---: |
| 1 | 205.508 ms | 189.558 ms |
| 2 | 223.945 ms | 207.529 ms |
| 4 | 258.993 ms | 240.432 ms |
| 8 | 329.142 ms | 328.559 ms |
| 12 | 389.200 ms | 385.006 ms |
| 16 | 451.064 ms | 446.623 ms |

The native lookup run matched 40 greedy output IDs. It emitted at
5.19143 tokens/s over 24 measured arrivals, with 3,012 ms to first
token and 190/198 ms p50/p95 arrival gaps. Only two lookup proposals
were accepted over 37 verifier passes. The earlier timed K4 lookup
run reached 5.27357 tokens/s with the same output IDs.

From a clean checkout of `65d48d8` on Godzilla:

```bash
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-wide-bf16-k8.sh RUN_TAG
```
