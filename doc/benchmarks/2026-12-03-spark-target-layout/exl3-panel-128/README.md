# Four-warp EXL3 verifier projection

Source e0aa4e6 matched both complete numerical captures and changing
prefix rollback. The perfect-proposal code diagnostic matched all 160
emitted IDs at 38.94 tokens/s over 144 timed arrivals. The single
unpadded control measured 38.2572 and the padded eight-warp control
measured 37.7062. A repeat is needed to establish the size of the
difference.

The four-warp SM121 entry assembled with 62 registers, 10,560 shared
bytes per CTA and zero spills. Each output sums the original FP32
partials in their original order.

```bash
git switch --detach e0aa4e6
VYBFORGE_BENCH_ORACLE_EXL3_THREADS=128 VYBFORGE_BENCH_ORACLE_NUMERIC_GATE=1 \
    bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verifier-oracle.sh \
    RUN_TAG code
```

[Code diagnostic](oracle/oracle-timing.log) · [Numeric gate](gate/numeric-check.log)
