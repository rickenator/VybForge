# Sixteen-row target verifier diagnostic

This CLI diagnostic supplies the next known greedy tokens as
proposals. The native target still verifies every proposal and emits
each result through the ordinary CLI path. The Vyb benchmark
extracts the frozen proposals, labels the result as diagnostic, and
rejects these logs in the serving benchmark.

Code matched all 160 native greedy output IDs. The target accepted
all 149 supplied proposals across 10 passes. It measured 38.2572
tokens/s over 144 CLI arrivals, with a 417 ms median positive
gap. This measures the current target on the fixed code sequence
with a perfect proposal source and zero draft-model execution.

Run from a clean checkout of 484ba77 on Godzilla.

```bash
script=doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verifier-oracle.sh
bash "$script" RUN_TAG_CODE code
bash "$script" RUN_TAG_MATH math
```

[Code timing](code/oracle-timing.log) · [Code token check](code/parity.log)

Math also matched all 160 native greedy IDs and accepted all 149
supplied proposals across 10 target passes. It measured 38.5027
tokens/s over 144 CLI arrivals with a 413 ms median positive gap.
Time to first token was 2,901 ms for code and 3,480 ms for math.
[Math timing](math/oracle-timing.log) · [Math token check](math/parity.log)
