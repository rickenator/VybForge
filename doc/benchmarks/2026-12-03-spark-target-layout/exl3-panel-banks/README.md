# EXL3 shared-bank layout

The paired captures, changing-width rollback and 160 code output IDs
matched. The code verifier diagnostic measured 37.7062 tokens/s with
supplied proposals. Its unpadded control measured 38.2572. These are
single diagnostic runs on the same prompt.

The padded kernel assembled at 80 registers and 10,560 shared bytes
per CTA for the pipelined entry, with zero spills.

```bash
git switch --detach a65a738
VYBFORGE_BENCH_ORACLE_NUMERIC_GATE=1 \
    bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verifier-oracle.sh \
    RUN_TAG code
```
