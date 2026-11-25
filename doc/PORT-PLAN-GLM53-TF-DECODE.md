# Port plan: TensorFold's decode model into the Vyb engine

Status: PLAN, written 2026-11-25 after rounds 243-245. No code exists for stages A+ yet.
Owner: the Vyb engine track (`native/host/glm_serve.vyb` + `native/glm53/glm_engine.vyb`).
Reference implementation: TensorFold v0.6.0 + the Mia-AiLab recipe's patches, on lefty at
`/srv/models/mia-tf` (32 patches, ~12k added lines; source lives inside the image
`tensorfold-glm53:v0.6.0`, not on disk).

## Why this plan exists

Measured on the same two Sparks, same checkpoint family:

| engine | 45-layer token | notes |
|---|---|---|
| TensorFold v0.6.0 (+patches) | **11.4-14.4 ms** (math 87.7 / code 69.6 tok/s, 4-stream agg 85.6) | 4bpw packed resident, 88.50/87.13 GB per node, fp8 dense, graph-captured rounds, DFlash2 drafts |
| this engine, after rounds 243-245 | **23-29 s** (0.04 tok/s) | f64 host dequant + f64 GEMMs, most weights re-read per token, no graphs, no speculation, R=1 |

That is a ~2000x gap, and rounds 243-245 proved it is not made of missing caches: they removed every
per-token fixed cost they could find (stageS 8009 -> 963 ms, dt/alog 7774 -> 2 ms, hc-mix and DSA
vector deqs gone, 43.1 -> 23.0 s) and the remaining time is still dominated by per-token disk reads of
expert bytes plus f64 host maths. Those are symptoms of the execution model, not bugs in it.

The 45-50 tok/s bar is therefore NOT hypothetical, and it is not reachable by shaving deqs.
It needs the same three structural moves TensorFold makes. This document is those moves, in order,
each with the gate that decides it.

## What TensorFold actually does (from the patches, by file)

Decode path, `tensorfold/families/glm5_next/cuda/`:

- `exl3.cpp/.cu/.py`, `exl3_mm.py` -- EXL3 4-bit kernels, and matrices dequantised **per layer, on the
  device**, straight into a device GEMM. 0001 adds prompt-expert variants; 0016/0019 add decode variants
  (`dec_settings`, `dec_tile`, `reserve`) and a decode hc kernel (`hc.cpp/.cu`).
- `qmm.py`, `qmm.cpp/.cu` (tensorfold/cuda/kernels) -- quantised mat-mul dispatch: one entry point per
  weight format (fp8 `_matmul_f8` from 0002, 4-bit dense from 0005, EXL3 from exl3_mm) with `make_f8` /
  `stack_f8` builders. No f64 anywhere in the token path.
- `kda.py`, `kda_chunked.py` (0012, GB10 variant 0014, multi-stream 0026) -- the delta-rule recurrence in
  CHUNKED form: `_tri_inverse` over the chunk's triangular factor, then matmuls, with `chunked_reference`
  (f64) as the oracle and explicit tf32 rounding points (`mm_round`, `state_round`). The sequential
  per-token recurrence this engine runs on host f64 is replaced by a chunk-parallel form.
- `hcsplit.py` + `comm.py::exchange` (0010) -- the hc mix is SPLIT across ranks with a paired
  send/recv inside one NCCL group, not duplicated; `partials`/`out_proj`/`split_layers` carry it.
- `roce.cpp/.cu/.py` + `roce_proxy.c` (0006) -- a custom RoCE all-gather (`RoceGather`, `fits`,
  `all_gather`, HCA list from env) that runs ON the capture stream so it can be captured into a graph.
- `decode.py` (0013) -- decode ROUNDS: a round processes a window of rows (verify windows of 1-8),
  with `_Clock`/`_Late` for honest timing; `MLA_DECODE_ROWS = 64` sizes the buffers.
- `multi.py`, `pool.py`, `verify.py` (0030) -- several requests over one shared cache pool, `graphed()`
  per state, `slot_bytes`/`multi_draft_bytes` geometry, streamed admission.
- `dflash2.py`, `dflash2_multi.py`, `draft_sim.py`, `copy_drafts.py` (0007/0011/0021/0025/0027/0032) --
  speculative decoding: a separate drafter (incoai/GLM-5.3-Flash-DFlash2 or the checkpoint's own MTP
  head) proposes up to 5 tokens per round, including "copy drafts" mined from earlier context, and the
  target verifies the whole window in ONE forward pass. This is what makes 87 tok/s possible at all:
  a plain single-stream decode is capped near 21.7 tok/s by bytes/rank at the 235 GB/s floor, so the
  win comes from fewer bytes (4bpw resident) AND fewer rounds per token (speculation).

## What this engine already has (so the port is smaller than it looks)

- `res_upload` + `deq_bf16_res`: dequantise from a DEVICE-resident packed tensor with no disk read and no
  upload (round 211b, verified bit-identical to `deq_bf16` on identical tensors).
- device GEMM entry points: `gemm32_p/gemm32_r` (f32), `bfgemm_p` + `mm_bf16` (bf16 from checkpoint bytes),
  `gemm` (f64). All take DEVICE pointers.
- EXL3 dequant kernels already in `native/build/exl3.ptx` (`exl3deq`, `exl3deq32`, `exl3dq1s`, `exl3dq1s4`,
  `exl3hgen`, hadamard 1/2), i.e. the 4-bit expert path exists on the device.
- **CUDA graph capture already works in Vyb**: `native/host/ridge_decode.vyb` does
  `cuStreamCreate` -> `cuStreamBeginCapture_v2` -> `cuStreamEndCapture` -> instantiate/launch. There is a
  working in-tree example, so stage D is not a language question.
- NCCL via FFI (`ncclCommInitRank`, `ncclAllReduce`); `ncclAllGather` is not yet bound.
- Flat host caches for every immutable per-layer vector (rounds 243-245) -- keep these, they are correct
  and orthogonal.

## What is missing, in the order it must be fixed

### Stage A -- packed full-share residency, dequantised on the device

STATUS: the POLICY is built and verified; the MECHANISM is wrong. Round 235 already put each rank's
packed expert trellises in a device slab (`VYBFORGE_VRAM_GB`, 45 GB at NLAY=45), gated it at 5.07e-14 with
both ranks equal, and took the expert path from 330 to 140/190 ms/layer. What round 245/246 add is the
reason it does not show up in the step:

### Round 248: DSA attention residency works (619 -> 41 ms/layer) but the DSA FFN is a SECOND, INLINE
### expert loop in glm_serve that OOMs the device -- reverted until that is understood

RESOLVED in round 249 -- see below. The blocker was NOT memory.

Attempted: the DSA site's nine GEMM weights (fnA, qa, qb, kva, wqb, wk, wproj, gatei, gw) on bf16_dev +
mm_bf16 with mb16_setup(16384, 8*16384) (q_b needs N = HEADS*NOPE = 16384 -> KSP*N = 131072 floats of
partials; the old capN was 8*8192 and mm_bf16 refused the shape, silently falling back).

WHAT WORKED, measured at NLAY=6 (single): the DSA mix phase -- which is where those nine deqs live --
dropped from **619 ms/layer to 41 ms/layer**. That is the largest single-window win of the whole port so
far, and it is the part to re-land first.

WHAT BLOCKED IT: the run then dies in the DSA layer's FFN with
    MMSYNC rc=700 M=1 N=288 K=4096      (the CUDA context faults first)
    EXL3FAIL32 fdalloc  x3
    CHAIN_FAIL deq expert 19
    DEVMEM expert N used=45.7 GB and climbing ~20 MB per expert
Two facts follow, and they are the next investigation:
  1. **The decode path's DSA layer does NOT use `moe_tail_step`.** `tail_site` has exactly one caller
     (line ~1019, the prefill), so the DSA layer's MoE runs an INLINE expert loop inside glm_serve with
     its own f32 deq (`exl3_deq32f`) and its own memory handling -- that is why no `FDEC on/off` line
     appears in those runs and why the suh/svh work in `moe_tail_step` does not apply to 11 of the 45
     layers. This loop grows the device by ~20 MB per expert and takes the process to ~46 GB at NLAY=6,
     where it faults.
  2. The first fault surfaces as rc=700 at M=1 N=288 K=4096 -- i.e. on the indexer gate (d_gw), the one
     DSA GEMM that was NOT converted. Whether that is the cause or the first visible symptom of the
     memory exhaustion is not yet established; do not assume.
REVERTED to 83df44e (the verified suh/svh state); the DSA-attention residency is preserved as the diff to
re-apply once the inline loop is fixed. Evidence: artifacts/tp2/m3y_dsa6{,b,c,d}; the DSA-attempt sources
are parked at artifacts/parked/*.dsa_residency and still staged on lefty
(/srv/models/vybforge/native/{host,glm53}/, md5 e6c02f3 / 2e0ec4e).

CORRECTION to the "OOM" reading above (round 248 continued): the failure is an ILLEGAL ACCESS, not memory
exhaustion. Proof: m3f_fnA_chk completed with the device at **68.8 GB**, while the DSA run died at 46.5 GB.
The sequence is `MMSYNC rc=700` (a fault) -> context dead -> three `EXL3FAIL32 fdalloc` -> `CHAIN_FAIL deq
expert 19`. The prefill's `DEVMEM expert` series is FLAT (336 samples at 46.4-46.5 GB), so the prefill loop
does not leak; the fault is inside the DSA decode layer's FFN, which is the *inline* expert loop in
glm_serve (lines ~1941-2035) -- it deq's three 67 MB f64 buffers per routed expert with `exl3_deq32` and
frees them with a direct `freedom { cuMemFree_v2(...) }` block present in the source, so the next step is to
find which buffer the faulting shape actually touches. The first suspect is the indexer gate (d_gw,
N=288 K=4096), the one DSA GEMM left on the f64 path in that attempt.
Also: the DSA inline loop resolves NINE tensor names and does NINE `gx_read`s PER EXPERT PER TOKEN before
any maths -- with 8 routed experts x 11 DSA layers that is ~800 resolver calls per token, the same class of
cost the suh/svh work removed from the KDA path. It should be converted to the resident map for the same
reason, and it is where the DSA layer's FFN time goes.

### Round 255: STAGE B IS A DEAD END HERE -- AND A CORRECTION: THE FUSED MATVEC IS ALREADY IN DECODE

**CORRECTION FIRST.** I claimed the fused EXL3 decode matvec was wired only into the prefill. That was
wrong, and the way it was wrong is worth remembering: I saw `tail_site` launch `mvn_run` and concluded
from the absence of that name in `moe_tail_step`'s body that decode did not use it. It does -- through a
callee. `fused_proj` (glm_engine:4462) launches `fxb` -> `mvn_run` -> `fyb` (4517/4520/4528), and
`moe_tail_step` calls `fused_proj` for gate/up/down (5143/5163/5194) with the resident slab pointers
(`qss=1`). **The decode path already runs TF's fused matvec.** The lesson: follow the call graph
(grep the callee, then its callers), never conclude "unused" from a name's absence in one function body.

STAGE B, measured: the device-resident chain (mm_bf16_d + rmsnorm_blk behind P6_DEVRMS) is
BYTE-IDENTICAL to the host path (chain 935093 bytes, diff clean, 37 digest rows) and 1035 ms against a
1033 ms baseline -- no win. Arithmetic: a 16384-wide f64 row is 128 KB, ~80 us to DtoH at 1.6 GB/s, ~3
crossings/layer x 45 = ~10 ms of a 20 s step (0.05%). On a unified-memory GB10 with the row already in
host RAM an explicit activation copy is cheap. **Retract "A -> B is where the physics is" for this
hardware.** The kernels stay (correct, and the dataflow is cleaner) but they are not the lever.

WHAT IS ACTUALLY LEFT TO PORT, from the measured budget (healthy machine, 20.05 s step: attention 8.7 s,
FFN 5.2 s, prologue 5.1 s, tail 1.1 s) and from the storage finding:
  1. the step is STORAGE-LATENCY bound (lefty vs righty: 6.1 vs 0.93 ms per 4K read -> 5990 vs 1035 ms
     at 6 layers). Anything that removes a per-token weight read is worth more than anything that
     removes arithmetic.
  2. attention sites 8.7 s have never been split top-down.
  3. the prologue's 4-5 s is NOT the index read (measured free, twice) -- it still needs its own
     dissection.
  4. `delta_rule_step`, `hc_glue`, `rms_rows` remain host f64 loops; rmsnorm_blk now gives the device
     form for the norm half of that.

### Round 254: THE MYSTERY WAS LEFTY'S DISK -- 1050 ms on righty, 5990 ms on lefty

The cross-machine test settled it. Same binary, same NLAY=6/NSTEPS=2/`P6_BF16_ATTN=1`/`P6_BFCACHE_GB=16`,
same local checkpoint, run as a WORLD=1 rank on **righty**: prologue 35/45 ms, steps 2966/**1050** ms,
CHAIN_OK. On **lefty**, minutes earlier, identical source: prologue 1967 ms, steps 4048/**5994** ms.
Righty reproduces round 251's 1028/1047 ms exactly; **lefty is the degraded node**.

Localised to storage, both nodes measured minutes apart:
    4K direct reads x200:   lefty 1.218 s (6.1 ms each)   righty 0.185 s (0.93 ms each)   6.6x
    1 GB sequential read:   lefty 916 MB/s                righty 2.9 GB/s                  3.2x
Same drive model (ESL01TBTLCZ-27J2-TYN), same scheduler, same fullness, no nvme errors in dmesg, no
swap, no memory pressure, governor=performance. That is the whole story: the decode path does per-tensor
`gx_read` (open+seek+read) per layer per token, so **step time is a direct function of storage latency**.
6 layers x ~100 tensors x 6.1 ms ~ 3.7 s is the lefty/righty gap almost exactly.

Consequences: every timing from m4o onward was taken on a degraded lefty and is NOT comparable to
round 251's pair 22.08 s / single 22.05 s / gate 2.00e-14, which stay the reference. Leftly's drive needs
`smartctl` as root (Rick's hands) before any further measurement there. And the useful lesson: at 6 layers
righty's 1050 ms still holds roughly half a second of read latency, which is the quantitative case for
Stage A residency -- the step is currently closer to a disk benchmark than to a GPU one.

Also corrected: `tp_rank.sh` has preferred the local checkpoint on both nodes since an earlier round, so
round 253's "everything read over NFS" was wrong; the `GX_DIR` passthrough is belt-and-braces.

### Round 253: THE INDEX READ IS FREE (A/B SETTLED) -- AND THE MACHINE FELL OFF A CLIFF

The question round 252 left open ("is the 15.6 MB per-token index re-read the 4-5 s prologue?") is
answered with interleaved A/B runs against ONE binary (`VYBFORGE_IDX_REFRESH`, read once at startup and
compared as a flag; `scripts/ab_idx_read.sh`, `scripts/ab_idx_read45.sh`):
    6 layers, 3 interleaved pairs, prologue:  1046/1050/1049 ms with the read vs 1963*/1044/1071 without
    45 layers, pair + slab, 2 legs:          1999/13982 ms with  vs 2019/14020 ms without   (<0.3%)
Both drift-free on the chain rows (31/31 bit-identical). **The read costs nothing in either state**, so
round 252's 4-5 s attribution was wrong, there is no free 20%, and the line stays. Critically, the 400 s
catastrophe **reproduces with the read present**, so the deletion is exonerated rather than blamed.

What the 400 s is NOT (each tested, not assumed): the filesystem (both nodes carry a full LOCAL copy at
/srv/models/glm53-checkpoint -- md5-matched -- while the engine default points at /mnt/apex, an NFS4 export
at 45 MB/s; `GX_DIR` now passes through and changes nothing); stale processes (righty had a leftover rank
holding device memory; killing it changed nothing); hardware (no throttle events, NVMe 1.6 GB/s, 20 cores
at "performance", no swap, memory pressure avg10=0.00).

What it IS: during a grinding step the CPU is 95% idle and the GPU 0% at 10.85 W -- the process is
BLOCKED, not computing. Layer windows show 3-17 ms of real work in step 1 with a ~340 ms/layer gap the
windows still do not cover. Three consecutive 6-layer runs: 5997/5066/5972 ms where the same source
measured 1047/1028 ms in round 251; interleaved local-vs-NFS at 6 layers: 5994/6010/5962/5023 ms.

**Therefore every timing from roughly m4o onward is invalid for comparison with the round-251 numbers.**
Reboot both Sparks, then re-baseline NLAY=6 (expect ~1030 ms) before believing any further measurement.

### Round 252: THE STEP FINALLY TILES -- AND 25% OF A TOKEN IS SPENT BEFORE THE FIRST LAYER

Three earlier attempts at a step budget used windows that do not tile (every SEC marker is a SUB-window of
another one, so summing them double-counts). The instrumentation that does add up is now permanent:
  `SEC LAYER n=.. attn=.. ffn=..`   layer start -> end of the attention site, then the rest of the layer
  `SEC steppre` / `SEC steplayers`  the per-token prologue, and the layer loop
Measured, pair 45 layers with the expert slab:
    step 20.05 s = prologue 5.06 + attn 8.72 + ffn 5.17 + tail ~1.1
    with the gate's dumps and digests off (`SERVE_DUMP=0 DIGEST=0`) the prologue is ~4.0 s
So the honest current budget is: ATTENTION SITES 8.7 s, FFN 5.2 s, PROLOGUE 5.1 s, tail 1.1 s.

THE PROLOGUE IS A 15.6 MB READ OF `model.safetensors.index.json` PER TOKEN, through
`idxtext = gx_read_index(dir)` -- an assignment whose value is never read. It looks like free money.
Removing it is numerically invisible (every chain row bit-identical), but whether it is SAFE to remove is
UNRESOLVED: one 45-layer pair run without it was catastrophic (392 s/step), while the machine's own
variance on IDENTICAL source is 5x (6-layer step 1028 ms vs 5033 ms for the same build), so that 392 s does
not attribute to the removal either. Settle it with INTERLEAVED runs (present / absent, back to back) --
the same protocol the slab residency question required. The line is unchanged until then.

**Machine variance is the standing obstacle to every A/B in this file.** Two identical-source 6-layer runs
today: 1028 and 5033 ms. Any single-run comparison in this project is worth nothing; only interleaved pairs
that differ in one knob, repeated, are evidence. This is now the first thing to control for before believing
any number below.


### Round 251: DSA FFN ON THE SHARED TAIL -- moe_tail_step SLOT-PARAMETERISED (gate 2.0e-14)

The right fix for round 250's false start: `moe_tail_step` hard-coded the KDA-n>=3 slots (fnF 17, base 18,
scale 19, ln2 13), so the DSA branch could not call it. It now takes those four as parameters:
  KDA n>=3: 17, 18, 19, 13        DSA: 18, 19, 20, 21     (router 22, shared 24/25/26: same on both)
The 260-line DSA inline FFN is deleted -- 11 of 45 layers stop resolving 9 names and reading 9 tensors per
expert per token, stop deq'ing three 67 MB f64 matrices per expert, and start using the resident slab, the
fused path and the suh/svh residency.
  NLAY=6   step 1969 -> 1047 ms; DSA stream agrees with f64 to 7.7e-07, attention digest bit-identical
  45 pair  step 22.08 s; layerbody 11.1 s total = DSA 547 ms/layer + KDA/dense 150 ms/layer
           (KDA MoE was 377-440 before the suh/svh residency: that is the residency paying off)
  45 single step 22.05 s
  GATE     pair (slab 70 GB) vs single (no slab): 2.00e-14, 51/90 bit-identical, logits PASS
Traps, both caught only by per-layer digests: the FFN slots are NOT the attention slots (passing 14/15/16
shifted the weights so layer 3 looked right to 4e-6 while layer 4's v0 flipped sign); and an EMPTY Vec
digests to n=0/sum=0, which a cross-run comparison reads as a 100% deviation -- the mlp digest is now
emitted only when mlp is non-empty.

STATE AFTER ROUND 251 -- the map is COMPLETE for both layer types:
  resident: attention q/k/v/o, f_a/g_a/f_b/g_b, hc mix (both types), stageS vectors, dt/alog,
            all nine DSA attention weights, shared expert, and every layer's expert trellises + suh/svh
  step composition (pair, 45 layers): layerbody 11.1 s (DSA 6.0, KDA/dense 5.1) + p2dsa ~2-5 s + the rest
  single 22.0 s / pair 22.1 s -- both at their best-ever values, and now EQUAL, which is what a
  split-but-duplicated-attention design should look like once the I/O stops dominating.
NEXT (in value order): the KDA/DSA attention sites' host f64 maths (Stage B/C -- `delta_rule_step`,
`hc_glue`, `rms_rows`, `gated_norm` are all still host loops and they are now the largest remaining terms);
then graph-captured rounds (D) and speculation (E).

### Round 250: THE DSA FFN CANNOT CALL moe_tail_step -- THE SLOT MAPS DIFFER (and CHAIN_OK does not validate)
The tempting cleanup -- delete the DSA branch's ~260-line inline FFN and call `moe_tail_step` like the KDA
path does -- is INVALID, and it produced a very convincing false positive:
  NLAY=6 step 1969 -> 1054 ms ("1.87x"), CHAIN_OK, logits argmax unchanged, gate would have PASSED.
  What actually happened: the DSA layer's streams went inf/NaN and every DSA digest saturates to
  **9223372036854775807 (INT64_MAX)**. The speed came from doing the wrong work.
WHY: the two layer types number their tensors differently, and `moe_tail_step` hard-codes the KDA map.
  KDA n<3:     17 fnA, 18 base, 19 scale        KDA n>=3: 14 fnA, 15 base, 16 scale
  DSA:  0 fnA, 1 baseA, 2 scaleA, 3 lnA, 4 qa, 5 qaln, 6 qb, 7 kva, 8 kvaln, 9 kvb, 10 o, 11 wqb,
        12 wk, 13 knw, 14 knb, 15 wproj, 16 ape, 17 gatei, 19 baseF, 20 scaleF, 21 ln2, 22 gw
  So for a DSA layer, `moe_tail_step`'s "slot 17 = fnA" reads the indexer gate as the hc-mix weight.
  The inline copy in glm_serve is NOT duplicated code -- it is a different tensor map, and that is why it
  existed. Converting it means making it SLOT-AWARE (or giving moe_tail_step a slot map argument), not
  deleting it.
LESSONS: (a) `CHAIN_OK` is printed unconditionally -- it reports that the loop finished, never that the
  numbers are sane; (b) a saturated digest is the tell for inf/NaN, and tp_pair.sh now fails a run whose
  chain contains INT64_MAX; (c) a big speed win with unchanged argmax is the signature of work not done --
  check the DIGESTS, not the tokens, before believing it.
REVERTED to 1f11dfc. The DSA inline loop remains the last hole in the map, and it needs the slot-aware
treatment (plus the fused/resident path it currently does not use).

### Round 249: THE BLOCKER WAS A NULL POINTER, NOT MEMORY -- DSA ATTENTION RESIDENCY IS LANDED AND GATED

Root cause: `d_gw`'s FETCH was made resident while its CONSUMER (`logits = mm_host(h2, R, H, d_gw, NE)`,
the indexer router) was not. With the weight resident, `d_gw` is 0, so the f64 GEMM was handed a NULL B,
which faulted the context -- `MMSYNC rc=700 M=1 N=288 K=4096` -- and the three `EXL3FAIL32 fdalloc` lines
after it are a dead context, not exhaustion (m3f_fnA_chk had run fine at 68.8 GB).
**Rule: for every tensor you make resident, grep its consumers and convert them in the same change.**
`grep -nE "mm_host\([^)]*d_X|gemm\([^)]*d_X"` is the check.

LANDED (commit 1f11dfc): all nine DSA GEMM weights on bf16_dev + mm_bf16, f64 fallback intact,
mb16_setup(16384, 8*16384) so q_b (N=16384) fits instead of being silently refused.
  DSA mix    376 -> 194 ms/layer single, 619 -> 41 in the pair with the slab
  p2dsa      single 4134 -> 2135, pair 6825 -> 4946
  GATE       pair (slab 70 GB) vs single (no slab): 9.74e-14, 47/90 bit-identical, logits PASS
  NLAY=6     drift 7.5e-06 vs the f64 DSA path; step 1993 -> 1969 ms
The step itself has not moved (single 26.1 s / pair 36.0 s in that sample; the machine was in its slow
state, layerbody 19.9 s) -- the per-window wins are what this bought, and `layerbody` is now the target.

  full-share TP=2 A/B, 45 layers x 2 steps, interleaved, identical code
    VRAM_GB=66: step 25.1 s | moekern read=1165 loop=2275 | layerbody 19891 | p2dsa 4254
    VRAM_GB=0 : step 38.0 s | moekern read=4183 loop=6764 | layerbody 28641 | p2dsa 8820
    VRAM_GB=0, same code, good machine state (m3n_dsa45): step 23.0 s | layerbody 16217 | p2dsa 4108

  and the coverage sweep that settled the question (round 247):
    VRAM_GB=82 pair: VRAM_READY gb=70 (every owned expert trellis resident) but the fill took 75 s and
    step t=1 = 37.0 s | moekern read=1380 cpy=7 | layerbody 29842 | p2dsa 10050
    -> the expert reads did drop, the copy is irrelevant (cpy = 4-7 ms TOTAL for 126 projections), and
    EVERYTHING ELSE got slower: p2dsa 2.4x, layerbody 1.5x. Filling 70 GB evicts the page cache that the
    still-streaming non-expert weights were living in (the DSA site alone deqs 17 tensors per layer from
    disk, the shared expert does a gx_read per layer, dense layers deq too).

  CONCLUSION (this kills the "remove the per-use copy" premise): an experts-only slab is a ZERO-SUM move
  on this engine -- you cannot cover the experts without evicting the cache that covers the rest.
  Residency has to be ALL-OR-NOTHING, exactly as the reference says ("judge residency where the rank holds
  its ENTIRE share in-process, and nothing is left to evict"). Coverage arithmetic from the sweep: experts
  70 GB + attention 8 GB (bf16-native in this checkpoint, already resident) + DSA weights ~2.4 GB +
  shared expert ~4.2 GB + hc/convs/norms -> ~85 GB/rank, i.e. the same ballpark as TensorFold's
  88.50/87.13 GB. It fits; what does not fit is a PARTIAL map plus a page cache doing the rest.

So Stage A is: make the resident map COMPLETE per rank (every tensor the decode path touches), then the
per-token reads go to zero and the page cache stops mattering. `deq_bf16_res(faddr, qdev, n, z)` and the
exl3 device deq already dequantise from a device pointer, so the work is the MAP, not new kernels:

  and the completeness rule is now measured, not asserted (round 247, second sweep): every residency
  configuration that is INCOMPLETE makes the run slower, because the fill evicts the page cache the
  remaining stream was using --
    pair VRAM_GB=78 + cache 16: slab 70 GB (all owned experts resident), bf16 map only 9 of the ~12.2 GB
    it needs -> read=2436 ms of su/sv operand fetches, layerbody 26045, step 35.9 s
    pair VRAM_GB=82: same shape, step 37.0 s
  With the experts resident, the MoE's `read=` timer is no longer expert trellises at all: it is the su/sv
  side vectors, which are NOT in the slab, and which are cold the moment the slab is filled.

  CONSEQUENCE FOR THE ORDER: Stage B is a PREREQUISITE for completing Stage A, not a follow-up. The
  complete map needs ~85 GB/rank, and the engine's transient f64 allocations (67 MB device buffers per
  projection, host round trips per layer) are what squeeze it out. Kill the transients first, then the map
  fits, then the reads go to zero and layerbody finally falls. Doing A before B cannot work on this box.

  AND THE READ COST IS NOT BYTES AT ALL (round 247, third measurement -- this is the one that redirects
  the work). With the slab filling every owned trellis AND a 2 GB host cache for the side vectors:
    moekern read = 3168 ms, res = 1573, step 47.9 s  (worse than both off)
  Arithmetic that matches the measurement: the resident expert loop makes SIX `res_get_host` calls per
  expert (su/sv for gate, up and down), i.e. 6 x 144 = 864 per layer, 36,288 per token across 42 layers.
  Each returns a String BY VALUE out of the cache vector -- no disk access needed for the return to cost
  a lookup plus a copy. At ~0.08 ms per call that is ~3 s/token, which is exactly what `read` reports.
  So the MoE `read=` timer is RESOLVER/COPY overhead, not I/O, and no cache size will move it.
  The fix is the one the plan already prescribes for a different reason: keep su/sv ON THE DEVICE next to
  their trellis (the slab's per-expert record grows from (trellis ptr,len) to (trellis, su, sv) each with
  ptr+len, uploaded once at slab build), and have the token loop hand `fused_proj` the resident pointers --
  it already takes dsu/dsv device buffers, so the change is to skip the HtoD and the String path, not to
  write a new kernel. Where the record is absent, the current path stays as the fallback.

1. A resident loader per rank: resolve the layer's tensors, sort by `(shard, offset)`, merge runs closer
   than 64 KB, ONE read + ONE upload per merged range, and address tensors as `base + (off - range_off)`.
   Verify a sample byte-for-byte against individual reads (the reference's rule -- a wrong delta feeds
   wrong weights and still looks fine).
2. Hold PACKED bytes resident for the rank's whole share (experts by ownership; ~88 GB/rank at TP=2 for
   the 4bpw checkpoint). Do NOT convert to a wider dtype for residency: bf16 residency is ~4x the packed
   size and can never fit 121 GB. The bf16-resident attention from rounds 239-242 is a transitional
   measure; keep the knob so it can be A/B'd, but the end state is packed residency for everything.
3. Route every per-token deq to the device-pointer form and DELETE the per-use DtoD copy: deq output stays
   on the device and feeds `gemm32_r` / `bfgemm_p` / the exl3 matvec directly (that is Stage B's work, and
   the two cannot be separated -- see the ordering note).

Gate A: the MoE segment (`SEC moekern` read+loop AND `SEC layerbody`) must DROP together, not just the
reads; per-layer chain digests BIT-IDENTICAL (same dtype, same maths -- only where the bytes come from
changes). If layerbody does not fall, the copy is still there or the memory budget is squeezing something
else: measure, do not proceed to C on it.

In 2026-11-25 terms: `VRAM_GB=66` with digests identical and `layerbody` below 16.2 s (the good-state
no-slab value) would be the first real residency win in this engine.

### Stage B -- keep the GEMMs on the device

Today the token path does `bulk_dtoh` to host, f64 host maths, `bulk_htod` back. Replace with device
pointer chains: deq -> `gemm32_r`/`bfgemm_p` -> next deq, and DtoH only for the final logits row.

Gate B: same numerics class as today's bf16 conversions (chain drift <= 1e-4 relative at 6 layers,
0 at 45 for pair-vs-single), and the per-layer `SEC` windows dropping the DtoH/htod time. Instrument with
the existing `SEC_DEQ SLOW` breakdown (`allocQ/allocO/htod/launchsync/free`) so the attribution is measured,
not assumed.

### Stage C -- chunked KDA (and chunked DSA) instead of the sequential host recurrence

`delta_rule_step` on host f64 is a per-token sequential loop over 64 heads x 128 x 128. TensorFold's
`kda_chunked` turns it into a triangular inverse plus matmuls. Port the maths with the SAME oracle
discipline the repo already uses: a f64 Vyb reference of the chunked form that must match the existing
sequential `delta_rule_step` to a stated tolerance before the kernel replaces it.

Gate C: per-layer max-abs vs the sequential path within a tolerance fixed BEFORE the run (the reference
used tf32 rounding points; expect ~1e-3 relative on the state, and check the chain digests), plus the
KDA window (`SEC p2kda` + `p2attn`) per layer dropping by the predicted amount.

### Stage D -- graph-captured decode rounds

A round = one decode step over a row window (1 row today; up to 8 for a verify window). Capture with the
`ridge_decode.vyb` pattern on a private stream, with the NCCL all-gather INSIDE the capture (bind
`ncclAllGather`; TF wrote their own RoCE gather for this, which is the fallback if NCCL's capture support
on this image misbehaves).

Gate D: identical logits to the uncaptured path (bit-level, since nothing about the maths changes), and the
per-round dispatch overhead (currently `SEC STEP` minus the sum of its segments) collapsing to <1 ms.

### Stage E -- speculation (the multiplier, not the enabler)

DFlash2 drafter (external, incoai/GLM-5.3-Flash-DFlash2) or the checkpoint's own MTP head (the stage
`mtp_stage_deqs` / `mtp_layer_step` code already in the tree, currently skipped with `SKIP_MTP=1` because
it faulted at startup). Up to 5 drafts per round plus context copy-drafts; verify the window in one pass.

Gate E: acceptance rate per round and tokens/round on a fixed prompt set, with the token stream identical
to greedy decode when the drafts are rejected (speculation must never change the output).

### Stage F -- multi-stream / shared pool

Only if serving concurrency is required after E. Patches 0030/0027/0029 are the reference (shared cache
pool, per-stream state, `slot_bytes` geometry). Out of scope until A-E are done.

## Ordering, effort, and what decides each step

A -> B is where the physics is (fewer bytes, no host round trip). C is the biggest single maths port.
D is the biggest single engineering win per line of code once A-C are in place. E is the multiplier.

Do not interleave: each stage has a numerical gate, and mixing two stages makes a failure unattributable --
which is precisely how rounds 240-242 burned runs (a knob difference read as a numerical failure).

Rough sizes, from the patch inventory: A ~300-600 Vyb lines + loader; B ~200-400; C ~600-1000 (the
chunked algebra and its oracle); D ~200-400 (pattern proven in `ridge_decode.vyb`); E ~800-1500 (drafter
wiring, verify window, cache handling). A and B are days; C and E are weeks of careful work.

## Risks that have already bitten this project

- **A partial cache is worse than none.** Judge residency only with the full share resident at TP=2.
- **A wrong coalesced offset feeds wrong weights and still "works".** Verify the mapping.
- **`mm_bf16` silently refuses an oversized shape** and falls back to f64: check `rows*K <= capK` and
  `KSP*rows*N <= capN`, and prefer a ref-vs-A-vs-B print over a belief.
- **Every launch-script knob must reach the engine.** A `#` inside the `env \` continuation drops the rest
  of the list; the tp_pair.sh/tp_rank.sh name split (ECACHE_GB vs P6_ECACHE_GB) silently ignored a knob
  until round 245. `TP_RANK_ENV` in the log is the authority.
- **Pair timings are a range**, not a number, while the expert path reads per token.
- **Determinism**: a 2-rank reduce is reproducible run-to-run but is not bit-identical to a single node;
  decide the tolerance before the run.

## Explicitly out of scope

- Vision, tool calling, the Anthropic Messages API, multi-request admission (0003/0023/0030).
- Prefill speed except where it blocks the decode gates (the engine's prefill already runs).
- Replacing the checkpoint or re-quantising: A-E work against the SAME 4bpw EXL3 checkpoint TF uses.

## First milestone after this plan is approved

Stage A, step 1-2, on the pair: a resident loader that holds each rank's ENTIRE share of packed bytes and
answers every per-token deq from device memory, measured on the 45-layer single-node and pair runs with
the existing gates:

    scripts/tp_pair.sh single 45 2 <stamp>        # chain digests must be BIT-IDENTICAL to m3n_dsa45
    scripts/tp_pair.sh pair   45 2 <stamp>        # then the gate: expect ~1e-13, logits PASS
    the number that decides it: SEC moekern read= on step 1, and SEC STEP t=1

If that measurement does not remove the reads (or the digests move), stop and fix the loader -- do not
proceed to B on top of a residency path that cannot answer for itself.
