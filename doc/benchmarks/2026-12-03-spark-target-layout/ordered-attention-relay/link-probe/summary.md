# Ordered attention exchange on the paired link

Both ranks matched every FP64 output against the ordered FP32 AllGather reduction, including cancellation cases. Each sample times 64 exchanges with CUDA events. The paired median uses the slower rank per trial.

| Attention rows | AllGather median µs | Ordered relay median µs |
| ---: | ---: | ---: |
| 1 | 70.06 | 51.89 |
| 4 | 60.71 | 62.08 |
| 8 | 114.30 | 81.79 |
| 16 | 179.91 | 80.41 |

Reproduce from 5e353c9 with `bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-attention-relay-probe.sh RUN_TAG`.
