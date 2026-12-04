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

The repeat with expert traffic counters enabled generated the same
40 tokens as the deferred-denominator trace. Each of the 42 routed
producer intervals corresponds to the expert counts from its layer
in the fourth round. The rank with more unique routed weights had a
longer producer interval in 34 of the 38 layers with unequal weight
buffers. The rank with fewer routed weights had the longer NCCL
interval in 34 of those 38 layers. Total routed bytes were 6.146 GB
on Lefty and 6.108 GB on Righty. Per-layer imbalances can create
waiting even when the two totals are close.

Run the same 40-token request with the route counters enabled from
the clean a9182ee checkout. Set `PROFILE_SCRIPT` to the absolute path
of `reproduce-hc-profile.sh` from this archive's parent directory.

```bash
VYBFORGE_DEVICE_NSYS=0 VYBFORGE_DEVICE_ROUTE_TRAFFIC=1 \
  bash "$PROFILE_SCRIPT" ROUTE_RUN_TAG deferred
```

On the ledger branch, set `ARCHIVE` to the absolute path to this
directory. The Vyb comparison uses the frozen deferred trace table.

```bash
VYBFORGE_BENCH_EXPERT_LEFT="$ARCHIVE/deferred-traffic/rank0.log" \
VYBFORGE_BENCH_EXPERT_RIGHT="$ARCHIVE/deferred-traffic/rank1.log" \
VYBFORGE_BENCH_EXPERT_TRACE="$ARCHIVE/deferred/collective-pairs.tsv" \
  /tmp/vyb-multiline-borrow/build/vyb-short-circuit native/host/glm_bench_route_skew.vyb
```
