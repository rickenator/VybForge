# Draft coverage at the same committed context

Each native diagnostic request advances exactly one target-verified
token per round and records the number of matching proposals at that
position. Both models were run at the same 159 consecutive positions
on each workload. All 640 emitted IDs matched their frozen greedy
references. The timestamps are diagnostic replay data.

| Workload | DFlash wins | MTP wins | Both miss first | DFlash minimum rounds | MTP minimum rounds | Either draft with hindsight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 49 | 21 | 14 | 53 | 58 | 51 |
| Math | 43 | 34 | 16 | 57 | 58 | 52 |

The hindsight calculation permits taking a shorter verified prefix and
ignores draft choice and execution costs. Even with perfect choices it
saves only two rounds on code and five on math versus optimizing each
DFlash prefix. These paired prompts do not justify a dual-drafter serving
path on their own.

Run the hardware diagnostic from a checkout of fad0738.

```bash
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-draft-coverage.sh \
  device-draft-coverage-v1
```

Run the native analysis from a checkout of d956c30. Set
`COVERAGE_ARCHIVE` to the absolute path of this archive.

```bash
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
for workload in code math; do
  VYBFORGE_BENCH_WORKLOAD="$workload" \
  VYBFORGE_BENCH_COVERAGE_DFLASH="$COVERAGE_ARCHIVE/dflash-$workload/rank0.log" \
  VYBFORGE_BENCH_COVERAGE_MTP="$COVERAGE_ARCHIVE/mtp-$workload/rank0.log" \
    /tmp/vyb-multiline-borrow/build/vyb-short-circuit \
      --module-path native/json --module-path native/tokenizer \
      --module-path "$VYB_STDLIB/network" native/host/glm_bench.vyb
done
```

The DFlash code runtime came from c1bbe3f. The launcher verifier omitted
`env` after generation. The follow-up at fad0738 compares the completed
log to greedy and resumes the three remaining lanes with the same
runtime source.
