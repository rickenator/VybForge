# Routed expert weight inventory over complete requests

The diagnostic at `c797e5a` records selected expert groups and row
multiplicities on both ranks for every routed layer and verification
round. It generated 160 tokens per workload, with all 320 IDs
matching the frozen native greedy reference. The Vyb report checked
complete and disjoint group ownership and counted 159 emitted tokens
after the seed for each request.

| Workload | Verification windows | Logical bytes along the rank critical path | Logical bytes with perfect balance | Routed-only estimate | With perfect balance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 55 | 414,004,371,456 | 367,008,325,632 | 86.82 tokens/s | 97.93 tokens/s |
| Math | 57 | 419,708,510,208 | 369,746,817,024 | 85.64 tokens/s | 97.21 tokens/s |

Each selected expert contributes 12,619,776 packed bytes. The estimate
uses the maximum rank-local byte count at each layer, with 226.051 GB/s
per Spark from the streaming reference. The balance control lets each
layer split its selected experts evenly across ranks at zero exchange
cost. These estimates are conditional on the recorded routes and the
sampled streaming rate. They exclude other weights and operations.

Reproduce on Godzilla from clean source `c797e5a`:

```bash
profile=doc/benchmarks/2026-12-03-spark-target-layout/reproduce-hc-profile.sh
VYBFORGE_BENCH_ROUTE_WORKLOAD=code bash "$profile" RUN_TAG-code route-groups
VYBFORGE_BENCH_ROUTE_WORKLOAD=math bash "$profile" RUN_TAG-math route-groups
```
