# Routed weight reuse across adjacent verification windows

The Vyb traffic verifier unions the per-layer expert IDs in adjacent
exact verifier windows. This replay uses the frozen 159 target rows
after the first emitted token. Each rank keeps its measured expert
placement. The byte count uses the larger rank's footprint at each
layer, including EXL3 trellis and both scale vectors.

| Maximum rows per group | Code routed bytes | Math routed bytes | Code weight-only tok/s | Math weight-only tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 197,953,806,336 | 187,214,376,960 | 181.57 | 191.98 |
| 32 | 148,900,737,024 | 138,186,547,200 | 241.38 | 260.10 |
| 64 | 113,098,432,512 | 104,062,672,896 | 317.79 | 345.39 |
| 159 | 55,703,691,264 | 52,157,534,208 | 645.24 | 689.11 |

The rates divide this logical footprint by the measured streaming
bandwidth of 226.051 GB/s per Spark. Doubling the window to 32 rows
reduces logical routed bytes by 24.78% on code and 26.19% on math.
The calculation assumes each selected expert is fetched once in a
merged window. It does not model repeated physical reads, dense
weights, activations, attention, communication, or draft acceptance.
There is no measured wider GPU graph in this result.

From Godzilla, run with the frozen Vyb compiler and the archived
rank logs in this directory.

```bash
tool=/tmp/vyb-multiline-borrow
export VYB_STDLIB="$tool/stdlib" VYBFORGE_BENCH_EXPERT_EMITTED=160
root=doc/benchmarks/2026-12-03-spark-target-layout/verifier-oracle-traffic
for workload in code math; do
    export VYBFORGE_BENCH_EXPERT_LEFT="$root/$workload/rank0.log"
    export VYBFORGE_BENCH_EXPERT_RIGHT="$root/$workload/rank1.log"
    for factor in 1 2 4 10; do
        VYBFORGE_BENCH_EXPERT_MERGE=$factor "$tool/build/vyb-short-circuit" \
          native/host/glm_bench_expert_windows.vyb
    done
done
```
