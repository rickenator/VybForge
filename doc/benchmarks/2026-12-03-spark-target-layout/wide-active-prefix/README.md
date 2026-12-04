# Active rows in the wide native verifier

These diagnostic code requests emitted 40 tokens and timed the final 24.
The full 45-layer gate separately compared all 138 captured tensors on
each rank. Every diagnostic output ID matched the frozen greedy prefix.

| Cumulative variant | Source | Code tokens/s | Measured tokens |
| --- | --- | ---: | ---: |
| Active routed experts | 552ff7c | 3.07771 | 24 |
| Panel attention | 6c1033e | 3.56718 | 24 |
| Active vocabulary projections | 9a5c2ae | 3.80892 | 24 |
| Active shared and dense FFN projections | 3724b9c | 3.81801 | 24 |
| Active packed KDA projections | d95e91a | 3.86225 | 24 |
| Active DSA cache and attention | a989523 | 4.08094 | 24 |
| Active KDA state updates | 42daa88 | 4.83578 | 24 |
| Active router projections | 591182e | 5.27357 | 24 |

For each candidate, cleanly build its source commit and run
`bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-wide-dsa-panel.sh RUN_TAG`
from that checkout on Godzilla. The script runs both ranks on Lefty
and Righty. Report the 40-token CLI using `report-wide-cli.sh` from
d95e91a. The release benchmark uses three 160-token requests for each of
code and math, plus the long-context repeats.

The separately profiled fourth lookup pass had zero proposals. The
active vocabulary panel reduced its GPU projection from 22.422–23.107 ms
to 4.047–4.990 ms and overall target replay from 296.4 ms to 259.1 ms.
The FFN variant measured 263.6 ms for the same pass. Its caller timing
was effectively flat. KDA preparation and recurrence still took about
38 ms in that trace. The active-state variant binds both to the same
device-side prefix count as the projections.
