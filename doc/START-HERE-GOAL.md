# START HERE — the 45 tok/s goal

Read this first. It is the compressed state of the work; everything else is detail.

## The goal

GLM-5.3-Flash decode on the Spark pair at **≥45 tok/s single-stream (≤22.2 ms/token)**,
matching TensorFold on the same hardware. Budget at 235 GB/s sustained = 5.22 GB/token.

## The ledger (computed from the checkpoint's own config, doc/TOKEN-BUDGET.md)

    per expert/layer  3 x 4096 x 2048 = 12.58 MB at EXL3 4bpw
    top-8 per layer  100.66 MB   x 42 MoE layers  = 4.228 GB/token   <- the real requirement
    whole expert set 288 x 42                     = 152.2 GB
    non-expert (attention 11.0 measured + shared 2.1 + dense 0.9) = 14.0 GB, resident
    SINGLE node: 152.2 GB > 121 GB RAM -> streams NVMe -> 0.68 tok/s ceiling. EXCLUDED.
    PAIR: 76.1 + 14.0 = 90.1 GB of 121 GB -> fits -> 9.0 ms/rank floor = 111 tok/s ceiling.

## CORRECTED DIAGNOSIS (round 258, read attribution in gx_read -- this supersedes everything below)

    steady state, per step:  4.223 GB/token   2,127 reads   507 expert-sized   1,474 small
    = the ledger's 4.228 GB/token to within 0.1%
    one-time startup fill:   ~207 GB / ~137k reads (NOT per token)

The earlier "40.361 GB/token" and "114.590 GB/token" figures divided that one-time startup fill by
two steps. They are RETRACTED. We do NOT over-read: steady state already reads what the maths needs.
A step still takes 41 s, and 4.223 GB at NVMe speed is ~1.5 s, so **~39 of 41 seconds are
dequantise, kernel launches, host loops and syncs -- compute, not I/O.**

THE GOAL FOR THIS PHASE IS THEREFORE: kill ~39 s of in-step non-I/O work. The size split points at
507 expert-sized deqs + 1,474 small reads per token. Do NOT spend more time on the file system, on
read sizes, or on residency coverage -- those were measured and are fine.

## HISTORICAL (superseded -- kept only so the retracted numbers are not re-derived)

    rchar        80.72 GB / 2 steps = 40.361 GB/token   REPRODUCIBLE, byte-identical every run
    syscr        77,047 reads = 38,524 reads/token
    mean read    1.05 MB  (NOT 4 KB -- the earlier premise was wrong)
    read_bytes   varies 0% .. 71.4% of rchar with page-cache state, and step time follows it

So: **9.5x more bytes than the maths needs, ~25x more reads than the ~34 tensors/layer
require, and whether they come from DRAM or NVMe decides the step time.** The gap is not
kernel maths and not read size; it is read COUNT and residency.

## What the memory finding means (measured on righty, no CUDA process running)

    page cache held 57,290,072 kB (57.3 GB) of the checkpoint: 121-4-57 = 58 GB allocatable
    posix_fadvise(DONTNEED) over 110 files / 175.7 GB -> Cached 0.9 GB, free 63 -> 117 GB
The engine keeps a cache copy of weights it also wants resident: double residency on a
unified-memory part. That is why VRAM_GB=82 OOMed and 70 "worked". Fix = reads must not
populate the page cache (O_DIRECT / FADV_DONTNEED). The extern `posix_fadvise` declared at
module scope in gx.vyb BROKE the module (239 cascading errors, reverted) -- find the extern
idiom in a 20-line file first.

## THE ANSWER (round 259, measured): 45,618 driver calls per token

    launches 7,362/step (164/layer) + paramWrites 38,256/step (851/layer, 5.2/launch)
    = 45,618 synchronous driver round trips per token, ~484 us each = the 22 s step (I/O ~2 s)
    At a perfect 5 us/call that is STILL 228 ms/token = 4.4 tok/s, so the calls must GO, not
    merely get faster. TensorFold: ~0.5 ms/layer = 22 ms for 45 layers.

## WORK ORDER (do these in order; 1 is a prerequisite for 2)

1. COLLAPSE PARAM WRITES: one bulk HtoD per launch instead of 5.2 individual ones.
   - mm_bf16 alone writes 3 + 8 + 5 = 16 words one at a time, each a synchronous cuMemcpyHtoD.
   - Build the params block host-side in a Vec<Int> in slot order and upload it once
     (addr-of-data + one cuMemcpyHtoD of n*8), then launch. Expected: 38,256 -> 7,362 calls.
   - Gate: chain digests bit-identical. KSTAT prints per step (SEC KSTAT), so the count is visible.
   - Note: capture (item 2) REQUIRES stable params, so this is not optional.
2. CUDA GRAPH CAPTURE of the layer sequence (plan Stage D). 7,362 launches -> 1 graph launch.
   Capture on a private stream; bind the all-gather inside the graph (or use the RoCE gather).
   Gate: identical logits (bit-level beats the 5e-7 the fused path was gated at) and calls/token ~1.
3. Only then touch kernels; 45,618 calls is the wall, not the maths.

## Next actions, in order

1. Finish the VRAM=0 vs VRAM=70 A/B with the FIXED harness (scripts/measure_reads.sh
   [NLAY] [NSTEPS] [VRAM_GB]). Decide from it whether the 9.5x over-read is structural
   (count flat with the slab) or residency-driven (count falls).
2. Instrument gx_read with per-slot read counters (module-scope Ints -- counters are fine,
   the extern block is what broke). One 45-layer step, histogram vs the 34-tensor expectation.
3. Kill the duplicate reads (slab fill + deq both touching an expert's three tensors is the
   prime suspect), then the page-cache conflict, then take the slab to full coverage.
4. Only then batch (B=32/128) as a multiplier.

## Hard constraints

- RIGHTY ONLY for timing until lefty's NVMe passes `smartctl` (6.1 vs 0.93 ms/4K, 916 vs
  2900 MB/s, same drive model). The pair is required for the bar; righty alone cannot show it.
- Both racks are clean of stray ranks; `single_righty.sh` and `measure_reads.sh` kill by PID.
- `--compile` is the pre-launch gate (semantic-only misses codegen). TP_RANK_ENV is the env
  authority -- tp_rank.sh drops unlisted knobs silently.
- Chain digests are the gate. Measured dead ends, do not reopen: per-token index re-read
  (free), activation bus round trips (byte-identical, 0.05%), fine-grained SEC windows
  (20x unstable), Stage C/KDA recurrence (16% of the attention window).
- Measurement must fail LOUDLY: a stale-snapshot fallback already produced byte-identical
  numbers across two different configs. Three false signals this session came from
  instrumentation, not from the engine. Verify the harness before believing a number.

## Verified engine state (all gated, all committed)

rmsnorm_blk (block-reduction RMSNorm, D=16384, maxabs 3.6e-15), mm_bf16_d + rmsnorm_p
(device in/out, byte-identical chain), P6_DEVRMS dual path (proven, then flipped -- no
speedup: 1035 vs 1033 ms), fused EXL3 matvec already in decode via fused_proj, expert slab,
bf16 attention cache (11/16 GB), shared-expert residency.

## addr(Vec) EXPLAINED (not a bug) -- verified on silicon

    v<Vec<Int>> with 9 elements; upload 32 bytes from addr(v) and read back:
        word0 = 215833818183264   <- the ELEMENT DATA POINTER
        word1 = 9                 <- length   (equals v.len())
        word2 = 16                <- capacity
        uploading FROM word0 yields 1000 1001 1002 1003  <- the real elements

So addr(Vec<T>) = the address of the Vec HEADER struct {ptr, len, cap, ...}, not its elements.
That IS the documented addr() contract ("struct -> the storage address"); String is the special
case that yields its byte buffer. My earlier note that it "returned garbage" was me uploading a
header and reading its fields back. Nothing to fix in the compiler.

Consequences for the work order:
  - fixed-size array  -> addr(array) is the storage of the elements: one bulk HtoD works (proven,
    vec_addr_probe: 9/9 slots correct). This is the idiom the param collapse uses.
  - Vec               -> usable too, but you must read word0 out of addr(v) and copy from THAT
    pointer. One extra 8-byte load; prefer the array unless the size is runtime-variable.

## HARNESS TRAP (5th false signal, same root cause): shared /tmp paths + async readers

A poller left over from an earlier run read a HALF-WRITTEN chain file from the run in flight and
reported CHAIN_DIFFERS on a change that is bit-identical. The real gate, run to completion, said
CHAIN_IDENTICAL. measure_reads.sh now writes per-run log/chain paths (STAMP) and prints them.

RULE: never diff or grep a chain/log while a run is in flight, and never compare against a path that a
newer run may have overwritten. Snapshot the baseline under its own name (as /tmp/baseline_pre_pblock.txt
was) and only trust a diff taken after the run's own CHAIN_OK line appears.
