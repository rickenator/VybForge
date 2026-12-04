# Active verifier width on the paired Sparks

The three gate runs compared all 138 frozen captured tensors per rank
and verified rollback while taking prefixes of 1, 3, 5, 7, 4 and 2.
GPU timings include the target and vocabulary verification on a
warmed fixture. Each cell is the median of three event timings on
each of the two ranks.

| Active rows | K4 control | Grouped K8 | Adaptive K8 |
| ---: | ---: | ---: | ---: |
| 1 | 210.596 ms | 207.802 ms | 205.508 ms |
| 2 | 231.872 ms | 227.178 ms | 223.945 ms |
| 4 | 265.785 ms | 260.659 ms | 258.993 ms |
| 8 | 335.748 ms | 332.668 ms | 329.142 ms |
| 12 | 398.819 ms | 391.705 ms | 389.200 ms |
| 16 | 458.998 ms | 446.786 ms | 451.064 ms |

The adaptive version uses all 256 lanes for distinct columns when
at most four input rows are active. Other threads still clear the
padded partials. The full-width path keeps the four row groups.

Run the K4 and grouped K8 gates at 0ad8fab on Godzilla.

```bash
script=doc/benchmarks/2026-12-03-spark-target-layout/reproduce-wide-bf16-k8.sh
VYBFORGE_BENCH_GATE_ONLY=1 VYBFORGE_BENCH_WIDE_TARGET_K8=0 bash "$script" K4_TAG
VYBFORGE_BENCH_GATE_ONLY=1 VYBFORGE_BENCH_WIDE_TARGET_K8=1 bash "$script" K8_TAG
```

Run the adaptive gate at 3ee8810.

```bash
VYBFORGE_BENCH_GATE_ONLY=1 bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-wide-bf16-k8.sh ADAPTIVE_TAG
```
