# Native DFlash2 on Lefty and Righty

The draft checkpoint is pinned to
`incoai/GLM-5.3-Flash-DFlash2@7d74cdd881ed7e32c31175984a67823127b66cfe`.
The feature taps, checkpoint context projection, math kernels, complete
first layer and shortlist ordering passed paired controls.
The first-layer diagnostic's relative squared error was 8.61e-13 against
the independent FP64 fixture on each rank. This draft check is distinct
from the byte-identical target gate.

Every configuration completed eight single-stream HTTP requests.
All 160 IDs per request matched the same greedy reference.
The short workload medians use three runs of 144 measured output tokens.

| Configuration | Revision | Code accepted tok/s | Math accepted tok/s |
|---|---|---:|---:|
| Four-row target, independent draft picks | 030b5eb | 13.805 | 13.1399 |
| Four-row target, learned selector | 1bcbaf1 | 12.9345 | 13.278 |
| Eight-row target, learned selector | 1bcbaf1 | 10.9966 | 11.106 |
| Four-row target, BF16 tensor-core draft | f96da3b | 13.6493 | 12.9531 |

The four-row independent draft used 54 verification rounds on code
and 57 on math. The learned selector used 57 and 56 respectively and
added shortlist computation. Widening the target reduced those counts
to 45 and 43, with lower caller throughput. The tensor-core experiment
changed draft arithmetic only and preserved the caller's greedy output.

| Request | Prompt tokens | Accepted tok/s | TTFT ms | p50 decode ms | p95 decode ms |
|---|---:|---:|---:|---:|---:|
| code-1 | 60 | 13.8875 | 2529 | 0 | 220 |
| code-2 | 60 | 13.805 | 2570 | 0 | 221 |
| code-3 | 60 | 13.7628 | 2530 | 0 | 220 |
| math-1 | 82 | 13.1064 | 3609 | 0 | 223 |
| math-2 | 82 | 13.1447 | 3597 | 0 | 223 |
| math-3 | 82 | 13.1399 | 3593 | 0 | 220 |
| code-context-1 | 185 | 12.7524 | 8269 | 0 | 231 |
| math-context-1 | 202 | 11.7292 | 9075 | 0 | 234 |

- Rank 0 reached 2,290,456 KiB process RSS and 129,798,115,328 bytes sampled device memory.
- Rank 1 reached 2,292,700 KiB process RSS and 129,782,460,416 bytes sampled device memory.

The warmed coding trace at b47f7e8 recorded 21.22 ms for drafting,
175.86 ms through target verification, and 2.61 ms to commit context on
Lefty. Righty measured 21.23, 175.85 and 2.64 ms. The target's largest
kernel sums on Lefty were 59.56 ms for BF16 batched projections,
37.92 ms for routed EXL3 and 18.59 ms for lossless KDA projections.
Kernel sums may overlap. The original Nsight trace and its SQLite export
are retained on Godzilla under `device-dflash-profile-v1`.
[Draft architecture and checkpoint](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2).

Run on Godzilla using the pinned checkpoints and fresh artifact tags.
The tensor-core PTX uses Vyb `f9f5fd7a`. The normal build and Spark JIT
keep their existing compiler. The initial layer fixture can be recreated
with `make_layer_fixture.py`.

```bash
bash doc/benchmarks/2026-12-03-spark-dflash/reproduce-layer.sh 030b5eb
bash doc/benchmarks/2026-12-03-spark-dflash/reproduce-http.sh 030b5eb
bash doc/benchmarks/2026-12-03-spark-dflash/reproduce-selector-four.sh 1bcbaf1
bash doc/benchmarks/2026-12-03-spark-dflash/reproduce-selector-wide.sh 1bcbaf1
bash doc/benchmarks/2026-12-03-spark-dflash/reproduce-tensor-core-draft.sh f96da3b
bash doc/benchmarks/2026-12-03-spark-dflash/reproduce-profile.sh b47f7e8
```
