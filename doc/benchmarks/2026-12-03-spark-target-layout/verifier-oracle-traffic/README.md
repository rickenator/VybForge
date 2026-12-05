# Routed expert inventory with perfect proposals

The diagnostic verifies the frozen code output in ten target passes.
The Vyb report checks that rank ownership is disjoint and that every
active row contributes eight routed expert assignments per MoE layer.

The sum of the larger rank-local expert weight footprint at each
layer is 197,953,806,336 logical bytes for the 159 emitted tokens
after the seed. Perfect group balance would reduce that footprint to
183,466,303,488 bytes. These numbers include the EXL3 trellis and
both scale vectors for each routed matrix and count each active
expert once per layer per pass.

At the measured 226.051 GB/s streaming rate per Spark, this is a
routed-weights-only estimate of 181.57 tokens/s with the current
placement and 195.91 with perfect balance. It excludes the remaining
target operations and does not measure physical DRAM reads. The
uninstrumented perfect-proposal code run recorded 38.2572 tokens/s.

Run the instrumented diagnostic from a clean checkout of 3ece633.

```bash
script=doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verifier-oracle.sh
VYBFORGE_BENCH_ORACLE_TRAFFIC=1 bash "$script" RUN_TAG_CODE code
VYBFORGE_BENCH_ORACLE_TRAFFIC=1 bash "$script" RUN_TAG_MATH math
```

Math used 187,214,376,960 logical bytes along the rank critical path,
or 173,850,034,176 with perfect balance. At the same bandwidth the
routed-only estimates are 191.98 and 206.74 tokens/s. Each rank
verified ten windows and emitted all 160 expected greedy IDs.
