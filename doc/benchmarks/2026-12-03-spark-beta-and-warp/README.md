# Paired Spark KDA beta and EXL3 transform experiments

Each of the three HTTP suites emitted 160 tokens on eight requests.
Every token matched the frozen greedy reference. The short-context median
uses three requests per workload, timing 144 caller-visible tokens per run.

| Mode | Revision | Code accepted tok/s | Math accepted tok/s |
|---|---|---:|---:|
| Four-row linear | b26844c | 10.0925 | 10.4819 |
| Four-row tree | b26844c | 10.186 | 10.6501 |
| Tree with one root collective | c14f136 | 10.2258 | 10.6414 |
| Mixed width with parallel KDA beta | 68e9e96 | 11.0345 | 10.9058 |

The same-width control attributed most of the round reduction to wider
verification. Branches reduced the short coding request from 61 to 60
rounds and the math request from 60 to 58. Packing both root candidates
into one collective retained those round counts and the same greedy IDs.

Parallel beta products raised mixed-width throughput from 10.2005 and
10.0883 accepted tokens/s. Short-context TTFT was about 3.0 s on code and
4.25 s on math. Code decode p95 was 168–170 ms and math p95 was 172–173 ms.
The 185-token code and 202-token math requests reached 11.0092 and 10.1846
accepted tokens/s. Raw per-run timings and sampled peak memory are in
the native verifier reports and rank logs.

The EXL3 warp transform in 1c1daa6 retained all 138 tensors per rank
byte-for-byte on the four-row plus two-row rollback fixture. The median
four-row GPU fixture time was 185.23 ms on Lefty and 185.23 ms on Righty.
The original router build measured 203.04 ms on each rank on that fixture.
The warp gate used the original beta kernel. The combined implementation
has a separate end-to-end run queued.

Run on Godzilla with the recorded toolchain and checkpoint. Choose fresh
artifact tags on reruns.

```bash
bash doc/benchmarks/2026-12-03-spark-beta-and-warp/reproduce-linear-four.sh b26844c
bash doc/benchmarks/2026-12-03-spark-beta-and-warp/reproduce-root-exchange.sh c14f136
bash doc/benchmarks/2026-12-03-spark-tree-http/reproduce-beta.sh 68e9e96
bash doc/benchmarks/2026-12-03-spark-beta-and-warp/reproduce-warp-gate.sh 1c1daa6
```
