# Paired head interval verification

Source 595433b matched both frozen 45-layer captures and all 160 fixed-code IDs.
The verifier accepted all 149 supplied proposals in ten windows and measured 39.1198 tokens/s over 144 timed arrivals.
This invocation supplies the proposals directly and measures the target path.

```bash
VYBFORGE_BENCH_ORACLE_HEAD_INTERVAL=1 VYBFORGE_BENCH_ORACLE_NUMERIC_GATE=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verifier-oracle.sh \
  NEW_RUN_TAG code
```
