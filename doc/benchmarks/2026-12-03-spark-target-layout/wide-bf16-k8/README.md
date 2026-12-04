# Aligned BF16 in the sixteen-row verifier

The paired full-model numerical files match. The median of the six
rank timings for a filled sixteen-row verification window was
448.927 ms, compared with 457.717 ms on the K4 control at 591182e.
These are fixture timings.

The 40-token native lookup diagnostic matched all greedy tokens.
It reached 4.84164 tokens/s over 24 measured arrivals, compared
with 5.27357 on the earlier K4 diagnostic. The request emitted only
two accepted lookup proposals across 37 rounds. Most rounds used one
active row. This configuration's sixteen-row scheduling did not
improve that caller workload.

Reproduce from a clean checkout of a2d730a on Godzilla.

```bash
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-wide-bf16-k8.sh RUN_TAG
```
