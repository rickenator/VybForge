# Paired target collective timing

All three traces cover the fourth code verification round, with four
rows and three emitted tokens. Each target interval contains 91 NCCL
calls. The exporter matches calls by ordinal and identical NCCL kernel
name. Local gaps run from the preceding collective's end to the next
collective's start on the same rank.

| Source | Sum of the shorter durations | Excess duration across both ranks | Calls with longer NCCL on the rank with a shorter local gap |
| --- | ---: | ---: | ---: |
| Packed DFlash | 2.707 ms | 19.122 ms | 83 of 91 |
| Projection prefetch | 2.521 ms | 17.064 ms | 85 of 91 |
| Deferred denominator | 3.063 ms | 21.109 ms | 83 of 91 |

Routed exchanges accounted for 12.081–13.476 ms of that excess.
The timings are consistent with the rank that reaches an exchange
first waiting for its peer. Excess duration is summed across ranks
and can occur in different layers. The sum of the shorter durations
is a descriptive statistic, since the Spark clocks lack a shared
trace time origin and intervals include any wait inside the kernels.

Export each paired Nsight report using the matching recorder version.
Then run the analysis on the two SQLite files.

```bash
python3 account_paired_collectives.py rank0.sqlite rank1.sqlite > collective-pairs.tsv
```
