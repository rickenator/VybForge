# Paired ahead-of-time serving

The full executable originally exported names that collide with libc.
CUDA returned driver status 999 from `cuDevicePrimaryCtxRetain` on Lefty.
A minimal executable linked against the same CUDA and NCCL libraries
returned zero. A private linker symbol map restored CUDA context creation
on both Sparks. The resulting executables have no defined dynamic exports.

Source b32333a passed both frozen numerical captures and all 1,280
emitted token comparisons. Code and math medians were 19.7965 and
19.0830 tokens/s. Extended code and math reached 18.5495 and 16.6128.
Raw reports contain per-run first-token and decode latencies and per-rank
peak memory.

Run from Godzilla with the paired runtime staged on both Sparks and the
frozen compiler, checkpoint and draft inputs available.

```bash
TP_VYB_DIR=/tmp/vybforge-aot-runtime-ad381b81c415ed43e105c8185d84cb6f06f18630 \
VYBFORGE_BENCH_AOT_RUNTIME_SHA=29f69364eb45ef52db318056e78d9f1c81a50765a6018740b5603a641de5dc73 \
VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 \
VYBFORGE_BENCH_DFLASH_Q4_QUERY_OUTPUT=1 \
VYBFORGE_BENCH_HC_DEFER_NORM=1 \
VYBFORGE_BENCH_KDA_PHASED=1 \
VYBFORGE_BENCH_TARGET_K8=1 \
VYBFORGE_BENCH_DFLASH_ADAPTIVE=1 \
VYBFORGE_BENCH_DFLASH_CONTEXT_OVERLAP=1 \
  bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
  RUN_TAG vocab-panel-exl-pipeline-hc-dot4a
```

The Vyb compiler source fix covers standalone and project executables.
[Compiler commit and ELF regression](https://github.com/rickenator/Vyb/commit/1b9ae2ad)
