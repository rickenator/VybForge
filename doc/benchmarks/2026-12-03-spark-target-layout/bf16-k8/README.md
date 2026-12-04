# Aligned eight-word BF16 layout

The aligned read places eight consecutive checkpoint words in one
128-bit load per output column. Every split retains the original
FP32 term order.

| Rows | K4 GPU time | K8 GPU time | Bit-exact partials per rank |
| ---: | ---: | ---: | ---: |
| 4 | 0.1367–0.1425 ms | 0.1049–0.1144 ms | 131,072 |
| 16 | 0.1865–0.1985 ms | 0.1715–0.1780 ms | 524,288 |

The sixteen-row control and candidate both use four row groups per
CTA. Timings measure repeated execution of the same matrix, using
paired K4, K8, K8, K4 measurements. These timings isolate the native
kernel and use the frozen activation fixtures named in each receipt.
The initial wide launcher was given a shorter fixture and exited
before comparing any partials. The published sixteen-row run used
the full fixture and checks its size before staging.

Reproduce from a clean checkout of 771e733 on Godzilla with the
pinned compiler and the two listed input fixtures available.

```bash
script=doc/benchmarks/2026-12-03-spark-target-layout/reproduce-bf16-k8.sh
VYBFORGE_BF16_PAIRS_ROWS=4 \
  bash "$script" k8-four /tmp/vybforge-bf16-mma-fixture.bin /tmp/k8-four-results
VYBFORGE_BF16_PAIRS_ROWS=16 \
  bash "$script" k8-sixteen /tmp/vybforge-bf16-wide-fixture.bin /tmp/k8-sixteen-results
```
