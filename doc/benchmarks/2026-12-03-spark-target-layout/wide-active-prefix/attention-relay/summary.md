# Ordered attention exchange in the full wide target

Both rank captures matched, including varying active widths and partial rollback. Each figure is the paired median of three warmed target windows. The slower rank is used for each trial.

| Active rows | AllGather median ms | Ordered relay median ms |
| ---: | ---: | ---: |
| 1 | 189.31 | 175.77 |
| 2 | 202.12 | 196.82 |
| 4 | 240.28 | 233.21 |
| 8 | 308.51 | 308.76 |
| 12 | 375.57 | 371.42 |
| 16 | 448.12 | 464.09 |

The relay helped the smaller active prefixes in this fixture. The end-to-end sixteen-row target time did not improve in this comparison, despite the link probe showing lower latency for that payload.

Reproduce from d3d7b5c with `VYBFORGE_DEVICE_GATE_ACTIVE_PREFIX=1 bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-wide-dsa-panel.sh RUN_TAG`.
