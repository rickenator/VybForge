# Combined native tree performance on Lefty and Righty

These are single-stream HTTP measurements. Each short workload used three
requests with 160 tokens emitted and 144 measured. Each complete trace
matched every greedy token. The eight-row gate matched 138 target tensors
on each rank byte-for-byte, including retention of the partial prefill.

| Configuration | Source | Code median accepted tok/s | Math median accepted tok/s |
|---|---|---:|---:|
| Tree and parallel KDA beta | 2f323f9 | 10.9823 | 11.396 |
| Tree, parallel KDA beta and EXL3 warp transforms | 7a35d5c | 11.9472 | 12.4042 |
| Eight-row linear MTP, beta and warp transforms | 04d535b | 7.74485 | 8.54093 |

Adding EXL3 warp transforms to the four-row stack raised both medians.
The eight-row linear MTP variant spent longer running draft steps and
target verification than its accepted blocks recovered.

| Request | Prompt tokens | Accepted tok/s | TTFT ms | p50 decode ms | p95 decode ms |
|---|---:|---:|---:|---:|---:|
| code-1 | 60 | 11.9671 | 2724 | 0 | 230 |
| code-2 | 60 | 11.9472 | 2690 | 0 | 229 |
| code-3 | 60 | 11.9393 | 2695 | 0 | 228 |
| math-1 | 82 | 12.4417 | 3842 | 0 | 229 |
| math-2 | 82 | 12.4042 | 3860 | 0 | 231 |
| math-3 | 82 | 12.3436 | 3852 | 0 | 235 |
| code-context-1 | 185 | 12.9136 | 8893 | 0 | 244 |
| math-context-1 | 202 | 11.4431 | 9702 | 0 | 252 |

- Rank 0 reached 2,332,096 KiB process RSS and 129,467,703,296 bytes sampled device memory.
- Rank 1 reached 2,331,232 KiB process RSS and 129,782,427,648 bytes sampled device memory.

The arrival clock has millisecond resolution. Multiple IDs delivered in
the same speculative burst can have the same timestamp, so use p95 and
throughput alongside p50 when comparing bursty runs.

Run from the Godzilla checkout using fresh artifact tags on reruns.

```bash
bash doc/benchmarks/2026-12-03-spark-combined-tree/reproduce-tree-beta.sh 2f323f9
bash doc/benchmarks/2026-12-03-spark-combined-tree/reproduce-tree-beta-warp.sh 7a35d5c
bash doc/benchmarks/2026-12-03-spark-combined-tree/reproduce-wide.sh 04d535b
```
