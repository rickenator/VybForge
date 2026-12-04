# Preserve expert reduction order across ranks

The paired Vyb probe moves one expert vector per active row across
the link, restores it to the logical owner's original assignment
slot, and invokes the existing ordered FP64 reduction. The fixture
includes sparse relocation and cancellation cases. Both ranks matched
their original reduction bit for bit.

The control measures the ordinary ordered combine. The candidate
times packing, an extra collective, restoring the values and the
same combine. The eight logical weights and their order remain
fixed. The probe measures a component of a sharding design.

Run both sizes from a clean checkout of 9c86b98 on Godzilla.

```bash
for rows in 4 16; do
  VYBFORGE_RELOCATION_ROWS="$rows" \
    bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-expert-relocation-probe.sh \
    "RELOCATION_TAG-$rows"
done
```

| Rows | Median control | Median with relocation | Added sampled time |
| ---: | ---: | ---: | ---: |
| 4 | 4.94 µs | 49.70 µs | 44.76 µs |
| 16 | 9.01 µs | 123.95 µs | 114.94 µs |
