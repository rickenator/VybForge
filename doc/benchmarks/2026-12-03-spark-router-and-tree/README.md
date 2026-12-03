# Paired Spark router and tree verification

The parallel router in 0ab91ba evaluates products in parallel and preserves the
original FP64 summation order. The mixed-width gate matched all 138 tensors per
rank byte-for-byte. All eight HTTP responses matched 160 emitted greedy tokens.

The single-stream verifier discarded the first 16 tokens and timed the
remaining 144 emitted tokens in each request. Drafting, target verification,
and request-stream synchronization are in the measured interval.

| Workload | Runs | Median accepted tok/s | TTFT ms | p50 decode ms | p95 decode ms |
|---|---:|---:|---:|---:|---:|
| Code | 3 | 10.2005 | 3223–3262 | 167–168 | 181–182 |
| Math | 3 | 10.0883 | 4588–4590 | 168–169 | 183–186 |
| Code, longer context | 1 | 10.2455 | 10539 | 174 | 189 |
| Math, longer context | 1 | 9.4793 | 11485 | 177 | 192 |

Sampled peak device memory was 129,362,247,680 bytes on rank 0 and
129,454,796,800 on rank 1. Peak process RSS was 2,327,828 and 2,326,436
KiB respectively. The native release verifier returned 2 because both
medians fell below 100 accepted tokens/s.

The branched target in 369b978 used a four-row tree with a rejected sibling
and a rejected tail. Its 138 fixture tensors matched the same reference on
each rank byte-for-byte. After committing the canonical path, the following
token matched all 45 layers and the logits from a fresh linear replay.
The gate logs record three additional rollback prefix lengths. This run
measured target windows and checked state fidelity. It did not time serving.

Run on Godzilla with the recorded toolchain and staged checkpoint. Choose
fresh artifact tags for repeated execution so neither run replaces these
receipts.

```bash
bash doc/benchmarks/2026-12-03-spark-router-and-tree/reproduce-router.sh 0ab91ba
bash doc/benchmarks/2026-12-03-spark-router-and-tree/reproduce-tree-gate.sh 369b978
```
