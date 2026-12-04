# Routed weight inventory by active verification width

Each row uses the same teacher-forced window after a 16-token fixture. Both numerical captures match the frozen reference. The inventory counts each selected expert once per layer and includes its packed weights and scales. The inventory omits dense weights, cache and activation traffic, and communication. CUDA events provide the paired timing separately.

| Rows | Lefty routed bytes | Righty routed bytes | Lefty singleton groups | Righty singleton groups | Paired median ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,296,799,232 | 1,943,445,504 | 182 | 154 | 178.51 |
| 2 | 3,445,198,848 | 3,230,662,656 | 192 | 194 | 203.83 |
| 4 | 5,540,081,664 | 5,161,488,384 | 292 | 277 | 238.89 |
| 8 | 8,808,603,648 | 8,543,588,352 | 440 | 438 | 313.16 |
| 12 | 11,256,840,192 | 10,499,653,632 | 518 | 486 | 376.26 |
| 16 | 13,869,133,824 | 13,074,087,936 | 637 | 609 | 456.96 |

At the measured 226.051 GB/s streaming bandwidth, reading the sixteen-row Lefty routed inventory once would take about 61.35 ms. This is a bandwidth model of the routed weights alone. The table records the cost of the complete current target replay.

Reproduce from 1616d0f with `VYBFORGE_DEVICE_GATE_ACTIVE_PREFIX=1 VYBFORGE_DEVICE_ROUTE_TRAFFIC=1 bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-wide-dsa-panel.sh RUN_TAG`.
