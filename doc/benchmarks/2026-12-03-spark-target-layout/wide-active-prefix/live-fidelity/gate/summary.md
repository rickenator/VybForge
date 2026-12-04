# Active-width numerical gate

Both ranks matched the frozen 138-tensor captures byte for byte. The
gate prefilled with 1, 3, 5, 7 and 4 active rows and verified two more
rows. It retained precisely the requested prefix after each window.

Three teacher-forced GPU-event samples per width use an identical
16-token committed prompt, with actual GPU work enabled only for the
specified prefix. The paired median uses the slower rank per trial.
The last column divides the number of verified rows by paired GPU time
and assumes every candidate is accepted and the draft costs zero.

| Active rows | Lefty median ms | Righty median ms | Paired median ms | Upper rate for this measured pass |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 195.10 | 195.18 | 195.18 | 5.12 |
| 2 | 214.43 | 214.50 | 214.50 | 9.32 |
| 4 | 242.58 | 242.59 | 242.59 | 16.49 |
| 8 | 317.80 | 317.88 | 317.88 | 25.17 |
| 12 | 388.85 | 388.78 | 388.85 | 30.86 |
| 16 | 436.19 | 436.28 | 436.28 | 36.67 |

To reproduce, check out 6c5bbb8 and run
`VYBFORGE_DEVICE_GATE_ACTIVE_PREFIX=1 bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-wide-dsa-panel.sh TAG`
from Godzilla. See both rank logs for the individual GPU-event samples.
