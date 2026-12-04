# EXL3 verifier kernel occupancy on both Sparks

CUDA reported the same limits on Lefty and Righty for 256-thread blocks.
The smaller expert panels use more registers and fit three resident
blocks per SM. The larger panel fits two.

| Variant | Shared bytes | Registers per thread | Blocks per SM |
| --- | ---: | ---: | ---: |
| Large panel | 34,880 | 48 | 2 |
| Large panel, pipelined | 34,880 | 54 | 2 |
| Small panel | 10,304 | 72 | 3 |
| Small panel, pipelined | 10,304 | 80 | 3 |

From clean source `4e5b0b5` on Godzilla:

```bash
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
make -j4 -f native/Makefile VYB=/tmp/vyb-multiline-borrow/build/vyb-short-circuit glm53-ptx
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-exl3-occupancy.sh \
  RUN_TAG /tmp/exl3-occupancy-RUN_TAG
```
