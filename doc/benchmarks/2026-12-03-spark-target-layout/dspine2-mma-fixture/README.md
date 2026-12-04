# Sixteen-row DSpine projection fixture

Each Spark matched all 6,144 signed integer dot products exactly.
The inputs are stored losslessly as BF16 and the fixture checks
all three output CTA tiles, both eight-row activation groups and
the reduction across eight K splits. It does not time serving.

Build `glm_dflash_mma.ptx` with the compiler at Vyb f9f5fd7a using
`make -f native/Makefile VYB="$mma_compiler" glm53-dflash-mma-ptx`.
Build `layer.ptx` with the frozen target compiler using `glm53-ptx`.
Place both files under `native/build` on each Spark and run from
the source root with the installed frozen Vyb toolchain.

```bash
tool=/srv/models/vybforge/toolchains/vyb-d78b0f69
VYB_STDLIB="$tool/stdlib" "$tool/build/vyb" \
    --module-path native/tensor --module-path "$tool/bindings/cuda" \
    native/host/test_glm_dspine_mma.vyb
```
