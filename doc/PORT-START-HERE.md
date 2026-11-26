# PORT START HERE — GLM-5.3 TF decode port, state at commit 52d2555

Read this before touching code. It is the distillation of a long session in which most of the work was
finding out which counters and which sites were lying. Everything here is measured, and the dead ends are
listed so they are not re-explored.

## The number

    goal   22.2 ms/token  (>=45 tok/s single stream, pair)
    now    ~20,000 ms/token
    TF     57 ms/step on this EXL3 checkpoint, 43.8 tok/s greedy = 57 ms x ~2.5 tokens/window

TF is at the memory read rate (10.7 GB at 208-220 GB/s). We are ~1000x off, and the gap is structural:
per-tensor f64 dequantise, per-call allocations, per-call launches, no graph capture. TF: weights resident,
4-bit tiles decoded straight into mma B fragments, one step per CUDA-graph replay.

Architecture in full, with sources: `doc/TENSORFOLD-ARCHITECTURE.md`.

## What is already true in the tree

- `DQ_NS = 0` by default: the per-dequantise `cuCtxSynchronize` is gone (276 syncs/token removed).
  Interleaved A/B: stageS 8,042/4,442 vs 8,864/6,989, mean -21%, 232/232 digests identical.
  `VYBFORGE_DEQ_SYNC=1` restores the old behaviour. (TOKEN-BUDGET STEP 37/38)
- The fused path `mm_bf16` already exists and is consumed for `q/k/v/o/fa/fb/ga/gb` at `glm_serve:2481`.
- `bf16_dev` per-(layer,slot) packed-weight residency works: 416 tensors, 11 GB, `budget=0` refusals.

## Dead ends, with evidence — do not re-explore

| avenue | verdict |
|---|---|
| raise `P6_BFCACHE_GB` (16 -> 32) | deqs 276 -> 276, stageS worse (7,022 vs 5,217). Used stops at 11 GB: only 416 tensors are ever asked for |
| free list for `cuMemAlloc` reuse | interleaved A/B: stageS better, total step worse; removed (STEP 34) |
| main-scope `smc` cache of f64 pointers | never grows; `.get()` returns 0 forever -- use the `bfch`/`dcache*` pattern |
| gating `ln`/`ln2`/`cq`/`ck`/`cv`/`onorm`/`b` on `bf16_dev` | these sites are already inside one-time `dcacheOK`/`sv_dcOK` blocks; gating them measured null twice and once broke the invariant at 2363-2365 |
| per-token index re-read, activation round trips, fine-grained SEC windows | measured free / 0.05% / unstable (earlier sessions) |
| page-cache dropping (fadv_janitor) | TF measured it as harmful too; it triggers page migration |

## The one thing that is NOT yet explained

`deqs=276` on the warm step, attributed by shape (STEP 35):

    62  n=8388608  z=4096    2048x4096 expert matrix
    53  n=393216   z=16384   24*HC*H  -- but the site at 2621 is inside dcacheOK, so NOT that one
    43  n=4096     z=0       a norm vector
    42  n=1179648  z=4096    288x4096 router
    34  n=262144   z=4096    64x4096
    31  n=8388608  z=2048
    11  n=16777216 z=0       4096x4096

Three of my attempts to map these to source lines were wrong because the obvious site was cached and the
real one was elsewhere. **Before editing anything, re-add the temporary `DQSITE n= z=` print in
`deq_bf16` (glm_engine) and slice the log between the two `SEC STEP` markers** -- that gives the per-step
attribution directly instead of by inference:

    awk '/SEC STEP t=0/{f=1;next} /SEC STEP t=1/{f=0} f && /DQSITE/{print $2, $3}' $LOG | sort | uniq -c

Then grep for that exact shape at each site and confirm with `dcacheOK`/`sv_dcOK`/`dcq` whether it runs
per step or once per layer. That check would have saved three false starts.

## The build, in order

1. **`mm_bf16`/`mm_bf16_d` at the sites the histogram proves are per-step.** Resident BF16 (load-time
   `bf16_dev` upload) plus the TF arithmetic: integer-BF16 weights into tensor cores, scale and bias in
   the epilogue, K slices fixed by shape and summed in order. Never an f64 matrix. 350-474 ms/layer.
2. **Grouped expert kernels** -- one program per (distinct expert, column tile, member tile); EXL3 16x16
   tiles decode straight into mma B fragments (`exl3.cu` header). 8 of 288 experts per token.
3. **CUDA graphs** per (history rows, KDA parity), NCCL captured inside -- removes 7,362 launches and
   38,256 param writes per token.
4. **Drafting** (MTP then DFlash2 policy) to turn a ~57 ms step into ~22 ms/token.

## Gates, every time

    vyb --compile is the pre-launch gate (--semantic-only misses codegen errors)
    bash scripts/measure_reads.sh 45 2 0     # single node, righty
    require: CHAIN_OK + 232/232 digests identical + rc=700 == 0 + the counter you changed
    never claim speed from one run -- interleaved A/B, one binary, report the spread

## Harness traps that cost hours (all now fixed, do not regress them)

- `tp_rank.sh` builds the engine env **explicitly**: a new variable must be added there or it is silently
  dropped. `TP_RANK_ENV` in the log is the authority for what actually ran.
- `measure_reads.sh` also builds its ssh env explicitly: pass the variable through its own line too.
- Its staging loop rsynced only `native/host` and `native/glm53`; `scripts/` was never staged, so node-side
  `tp_rank.sh` edits did not run. Now includes `scripts/`.
- Check the log for your new field (e.g. `deqns=1`, `bfgb=32`) before believing any A/B result.
- Kill by PID, never `pkill -f`. Flat `Vec<Float>` indexed `slot*stride`, never nested.
- lefty's NVMe is degraded: single-node timing on righty only.

## UPDATE: main-scope Vec device caches do NOT work here (three failures)

`dcq`, built in main exactly like `bfch` (push in a `while` loop before use), and used to hold already
dequantised pointers per (layer, slot):

- attempt 1 (`smc`, 2026-11-25 early): compiled, ran, digests identical -- but `.get()` always returned 0,
  so nothing was cached and deqs stayed 276.
- attempt 2 (`dcq` over 3 sites): ran, deqs 276 -> 265 (-11), step slower; reverted.
- attempt 3 (`dcq` over the 9 sites the static attribution proved per-step): compiled and ran to
  completion -- CHAIN_OK, digests IDENTICAL, rc700=0 -- but deqs 276 -> 265 (-11 of an expected ~138) and
  stageS 8,012 against 5,217 baseline. Reverted because it does not pay, NOT because it crashed: I first
  reported "engine died in setup" from a `pgrep` taken after the process had already exited, which was
  wrong. The -11 says `.get()` still returned 0 at most sites, so the main-scope Vec store is unreliable
  rather than fatal.

So: a main-local `Vec<Int>` sized by push is not a reliable device-pointer store in this program, even
though the isolated probe (`/tmp/vlen.vyb`) shows `len=2160` and working set/get. The caches that DO work
(`bfch` via `bf16_dev`, `dsaQB/dsaKVB/dsaO`, `dcacheF/G/U/D`) are declared and filled in their own
startup block and are read through module functions.

The next attempt should not try to re-create this pattern. Either (a) extend `bf16_dev`'s own table to
cover these slots -- it is proven and its budget is not the limit (STEP 39) -- or (b) take the TF route
directly: upload the weights as BF16 once at load and consume them with `mm_bf16`, with no f64 matrix and
no pointer cache at all.

## THE ANSWER: the 276 deqs are ENGINE-side, not in glm_serve

Chased to the end. `BF16_ATTN on: budget_gb=16` is in the log, `BD_HIT=416` and every other bf16 counter
is zero -- so `bfOn = 1`, `bf16_dev` is called, and it HITS. All the host-side consumers exist already:
`mm_bf16` is used for `vq/vk/vv` (glm_serve:2448-2456, each with an `mm_host` fallback), `vfnA` (1744,
2387), and the DSA set `vqa/vqb/vkva/vwqb/vwk/vga/vwproj/vdo` (1801-2058).

So the deqs are not in the host path at all. They are in `native/glm53/glm_engine.vyb`, in the tail
functions that own their own tensors:

    2898  d_fnA = deq_bf16(fbf, g_g_0,  24 * HC * H, HC * H)     <- shape 393216 / 16384
    2915  d_lnA = deq_bf16(fbf, g_g_3,  H, 0)                   <- shape 4096 / 0
    3079  d_fnA = deq_bf16(fbf, g_g_14, 24 * HC * H, HC * H)
    3086  d_fnF = deq_bf16(fbf, g_g_17, 24 * HC * H, HC * H)
    3208  d_ln  = deq_bf16(fbf, g_g_12, H, 0)
    3225  d_q   = deq_bf16(fbf, g_g_0,  H * HEADS * KD, H)      <- shape 16777216 / 4096
    3227  d_k   = deq_bf16(fbf, g_g_1,  H * HEADS * KD, H)
    3229  d_v   = deq_bf16(fbf, g_g_2,  H * HEADS * KD, H)

These are the histogram's 53 (fnA/fnF), 43 (ln), and 11 (4096x4096) entries; the expert-shaped
8388608/262144 entries come from `deq_auto` (502) in the same file.

WHY THIS IS GOOD NEWS: the engine already possesses both halves of the TF pattern --
`bf16_map_dev` (418, the same contract as `bf16_dev`) and `mm_bf16` (809) -- and already uses them for the
shared expert (keys layer*48+40/41/42). The remaining work is to give these eight engine sites the same
treatment, which is the port's item 1 and is now precisely located instead of inferred.

So every earlier attempt in the host path was aiming at code that was already correct.
