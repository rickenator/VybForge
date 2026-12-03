# First native tree-serving trial

b26844c served eight requests on Lefty and Righty. All 1,280 emitted token
IDs matched the frozen greedy reference. The existing verifier timed the
last 144 tokens per request and included draft work and target verification.

| Workload | Requests | Accepted tok/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
|---|---:|---:|---:|---:|---:|
| Code | 3 | 10.186 median | 3231–3355 | 0 | 264–268 |
| Math | 3 | 10.6501 median | 4584–4642 | 0 | 263–266 |
| Code, longer context | 1 | 11.1775 | 10565 | 0 | 280 |
| Math, longer context | 1 | 9.92146 | 11536 | 0 | 284 |

The client records whole milliseconds. Speculation releases multiple IDs in
one burst, so the median inter-token gap rounds to zero while the tail is
longer than in the two-row run. For the shorter prompts the tree completed
160 output tokens with 60 code or 58 math verification rounds. The two-row
run used 89 and 90 rounds respectively. The wider target costs more per
round and its code throughput was roughly unchanged. A four-row linear
control isolates the effect of the branch policy from the width change.

- Rank 0 reached 2,373,760 KiB process RSS and 129,746,673,664 bytes sampled device memory.
- Rank 1 reached 2,375,212 KiB process RSS and 129,707,266,048 bytes sampled device memory.

The 68e9e96 mixed-width gate also passed all 138 numerical tensors per
rank and rollback. Replacing serial beta products with CTA staging lowered
the median five-window fixture timing from 203.04 to 188.00 ms per window
on Lefty. The corresponding Righty timings agree to within 0.01 ms.
The separate mixed-width HTTP run measures the impact on actual serving.

Run from the Godzilla checkout with the pinned Spark toolchain. Use fresh
artifact tags on subsequent runs.

```bash
bash doc/benchmarks/2026-12-03-spark-tree-http/reproduce-tree.sh b26844c
bash doc/benchmarks/2026-12-03-spark-tree-http/reproduce-beta.sh 68e9e96
```
