# Packed shortlist unsigned ordering

The same signed-score fixture was run independently on Lefty and
Righty. It checks negative scores, tied tokens, both zero signs,
nonfinite inputs and an incomplete terminal tile.

| VybForge source | Godzilla kernel compiler | Lefty | Righty |
| --- | --- | --- | --- |
| `93e6c55` | Pinned `d78b0f69` build | Exited 5 | Exited 5 |
| `53bc3aa` | Pinned `d78b0f69` build | Passed 64 shortlist entries | Passed 64 shortlist entries |
| `93e6c55` | Clean `4dc62bcf` build | Passed 64 shortlist entries | Passed 64 shortlist entries |

The pinned compiler emitted signed 32-bit predicates for the
ordered UInt32 score keys. The kernel correction widens the unsigned
keys and produces unsigned PTX comparisons. The compiler correction
uses unsigned predicates directly for ordered comparisons of unsigned
integers. The compiler-only arm uses the original packed kernel
source. The Spark host test interpreter was the pinned compiler for
all three arms.

The clean compiler build at `4dc62bcf` passed 18 expression, nine
type, and 19 kernel tests. The host ordering regression returned
1 on the earlier compiler and 0 on the fixed compiler. A build of
the production `3f9f77d` serving kernels matched all 21 archived PTX
SHA-256 checks from its clean paired repeat.

Build the corrected kernel with the pinned Godzilla compiler and
run the native paired fixture from a clean checkout of `53bc3aa`.

```bash
export VYB_STDLIB=/tmp/vyb-multiline-borrow/stdlib
make -f native/Makefile VYB=/tmp/vyb-multiline-borrow/build/vyb-short-circuit \
  "$PWD/native/build/glm_dflash_block.ptx"
bash scripts/device_dflash_context_probe.sh RUN_TAG - ARTIFACT_DIRECTORY
```

For the compiler-only arm, run the same commands from `93e6c55`
with the Godzilla Vyb build and stdlib at `4dc62bcf`.
[Vyb compiler change](https://github.com/rickenator/Vyb/commit/4dc62bcf)
