# Performance ledger — GLM-5.3 Flash, dual DGX Spark (lefty + righty)

Target: 45 tok/s = 22.22 ms/token. Every row is a measured, chain-verified configuration unless marked otherwise.
Config unless stated: 45 layers, `VRAM_GB=82` (resident, `rsmiss=0`), DIGEST=0, both ranks alive, `P6_BF16_ATTN=1`,
`P6_BFCACHE_GB=16`.

| commit | change | ms/token | tok/s | validation | what it cost |
|---|---|---:|---:|---|---|
| (session start) | per-expert path, streaming | 12,134 | 0.082 | chain `9b68b010` | baseline |
| STEP 172 | fill reads into a runtime scratch (leak removed) | — | — | chain `9b68b010` | enabled residency at all |
| STEP 173 | full residency, 71 GB, `rsmiss=0` | — | — | CHAIN_OK both ranks | 21 GB free left |
| STEP 174 | residency bracketed C-R-R-C | 11,228 (median) | 0.089 | CHAIN_OK ×4 | −25.1% vs streaming |
| STEP 175 | `fused_proj` 5 syncs/projection removed (default) | 8,213 (median) | 0.122 | chain `9b68b010` | −29.8%; syncs 4,428→1,923 |
| STEP 176 | `mvn_det_run` 2 syncs removed | 9,011 | 0.111 | CHAIN_OK ×3 | syncs 1,923→194; step −12.5% in-bracket |
| best single measurement | — | **8,067** | **0.124** | chain verified | — |

## Current profile (m1b, 9,011 ms, resident, syncs=194)

    moestage    1,885 ms  (84 calls, 22.4 each)   <- expert path; the batched MoE work targets this
    layerbody     990 ms  (45 layers, 22.0 each)
    attnC         737 ms  (34)
    moexpert      649 ms  (164, 4.0 each)          (nested in moestage)
    p2dsa         580 ms  (44)
    p2kda         520 ms  (34)
    qkvB          495 ms  (34)
    stageS/preS   518 ms
    syncMs        978 ms  (194 syncs, ~5 ms each)  <- 11% of the step
    gemmn         152 device f64 GEMMs (mm_host)
    rshit 164 / rsmiss 0 / rcc 0 / rcr 0 / rce 0   <- nothing streams; the ukm/uvm rebuild is NOT in decode

## Bottleneck history (keeps the next session from re-deriving)

1. Disk streaming per expert group — fixed by full residency (−25%).
2. Blocking syncs per projection — 5,400 drains/token; now 194/step. Sync removal is FINISHED as a lever.
3. Weight-fill host leak (1,777 MB/layer) — fixed; this, not the device, capped residency at 47 GB.
4. `mm_host` is a DEVICE f64 GEMM + HtoD/DtoH + 2 syncs: 107 calls = 340 ms (4%). Not a priority after all.
5. Remaining: ~473 separately-timed regions/step, no single dominant one. Fusion/batching, not tuning.

## Open items

- STEP 177 all-experts MoE (`P6_MOE_BATCH`, default 0): written, compiles, ptxas-validated, **not yet gated**.
  Targets ~1.9 s of the 9.0 s.
- Attention block (p2dsa + p2kda + attnC + qkvB ≈ 2.3 s) is the next largest coherent target.
- ~2.6 s of the step is outside every existing timer — needs new instrumentation before it can be attacked.

## Rules that cost real time to learn

- Interleave arms (C-R-R-C / C-D-D-C) and compare medians; single-leg A/B reversed sign twice tonight.
- Never rsync the engine tree or `scripts/*.sh` while a pair job holds `/tmp/vybforge_tppair.lock`; test the lock with
  `flock -n -E 99`, never `pgrep -f tp_pair.sh` (it matches its own command line).
- A numeric path is never the default until it is chain-gated.

## Batched MoE path (P6_MOE_BATCH) — measured state, 2026-11-29

Built to collapse 24 expert projections per layer into 3 launches covering all rank-owned experts (the
ggml_mul_mat_id shape). Arithmetic in the kernels is byte-identical to the single-expert entries; only the
address resolution changed. Status: **runs, does not yet complete**.

What works (verified by printout, not assumption):
  - grid carries an expert dimension; per-expert pointer tables (trellis, su, sv) resolve from the slab table
  - expert-parallel lane selection matches the per-expert loop (expLo <= eid < expHi, stride stp=2 -> 4-5 owned
    lanes of the top-8)
  - the slab index arithmetic agrees with the fill's own formula (decode ekey=7776, eid=88 -> vix 17140 both ways)
  - gate and up projections complete; `SEC moebatch ok` printed 3 times in the last run

What fails: the DOWN projection returns an empty result (`MOEB_FAIL down len=0 want=16384`, E=4). Gate/up succeed
with the same buffers, so the fault is specific to the cw=H=4096 shape. Not yet diagnosed.

Five bugs fixed on the way, every one of them "plausible numbers, no error":
  1. xhat divides nin (input axis), not cw
  2. the mv kernel must derive the expert AND a local tid from the grid id
  3. reduce slot count is NS=(nin/64)*8 per expert, not a hardcoded 4096
  4. the lane->expert-id map: the slab is keyed by expert id, not lane index
  5. a borrowed Vec is not an address: device copies must use bulk_htod (addr(v) -> at(hdr)), else CUDA_ERROR_INVALID_VALUE
  6. buffer capacity must track each buffer's own high-water mark, not the sum of requested sizes
Also learned: pb32 must be 256 bytes for the +192/+200 slots; `borrow(x)` on an already-borrowed parameter is a parse
error (pass it bare); a local Vec does NOT need borrow() at some sites but does at others -- follow the compiler.

DECISION: parked. Expected gain was ~1.4 s of a 9 s step (15%). The documentation in
doc/PORT-PLAN-GLM53-TF-DECODE.md says a single-stream decode is capped near 21.7 tok/s by bandwidth and that the
reference engine reached 87 tok/s with SPECULATION (fewer rounds per token). MTP speculation is disabled in
scripts/tp_rank.sh because of an rc=700 startup crash -- the same bug family fixed tonight -- and is worth 2-3x,
against 15% for the batched path. Priority goes to MTP until it is either working or proven still broken.

## MTP / speculation — reachable, then blocked at the deq stage (2026-11-29)

`SKIP_MTP` was in NEITHER env list, so every previous "MTP test" silently ran the skipped path and reported
success. Now forwarded from tp_pair.sh. With `SKIP_MTP=0` the stage actually executes:

    TP_RANK_ENV ... skip_mtp=0 ...
    DEQFAIL alloc q rc=700 len=16777216      (x3)
    CHAIN_FAIL mtp stage deq

rc=700 is CUDA_ERROR_ILLEGAL_ADDRESS surfacing at an ALLOCATION, i.e. the context is already broken by an earlier
kernel that read a bad pointer. That is the same family as the two bugs fixed tonight (an mm_bf16 scratch refusal
returning EMPTY vectors, and a missing row offset feeding row 0's data to every row) -- so it is likely the same
kind of fix: find which of the 19 MTP tensors comes back empty and why.

WHY THIS MATTERS MORE THAN THE BATCHED PATH: doc/PORT-PLAN-GLM53-TF-DECODE.md states a plain single-stream decode is
capped near 21.7 tok/s by bytes/rank at the 235 GB/s floor, and the reference engine reached 87 tok/s with
speculation (a drafter proposing up to 5 tokens, verified in one forward pass). Speculation is a 2-3x multiplier on
rounds-per-token; batching is 1.5x on per-token cost. Neither reaches 45 tok/s while the base step is 8-9 s.

## The honest position after tonight (3h of cluster time)

    best verified step      8,067 ms/token   0.124 tok/s   (chain-verified, resident, syncs=194)
    target                  22.2 ms/token    45 tok/s
    gap                     ~363x

The levers measured tonight, in order of size achieved:
    residency             -25%   (bracketed C-R-R-C; best single 9,149 ms at rsmiss=0)
    sync removal          -30%   then -12% (5,400 drains/token -> 194/step)
    batching R=4          -37% per token at R=4 (1.58x), sub-linear because each row has its own expert stream
    batched MoE path      +15% expected, NOT yet completing (down projection returns empty)
    MTP speculation       2-3x expected, blocked at deq rc=700

None of these is a path to 363x. The remaining gap is the host-orchestrated layer body: ~473 separately-timed
regions per step, 194 syncs at ~5 ms each (978 ms), and every stage returning to the host. The next real step is a
device-resident layer body (attention included) plus CUDA graph capture -- and note that CUDA graph capture already
works in this repo (native/host/ridge_decode.vyb does cuStreamCreate -> cuStreamBeginCapture_v2 -> instantiate).

## MTP deq rc=700 — the failure is POSITIONAL, not tensor-specific (2026-11-29)

Instrumented all the stage deqs with (index, source bytes, returned pointer). Two runs, differing only in the ORDER
of the three shared-expert deqs:

    original order:  i=0..16 succeed (sources 8 KB .. 134 MB, pointers non-zero)
                     i=18/19/20 (three 16 MB shared-expert projections) -> ptr = 0
                     DEQFAIL alloc q rc=700 len=16777216
    reordered first: i=18/19/20 succeed (pointers non-zero), then the rest run and
                     "SETUP S3stage 19" prints -- the whole stage completes.

CONCLUSION: the three tensors are fine and memory is not the limit (a 134 MB allocation succeeded before a 16 MB one
failed). Something ACCUMULATES across the deq sequence that breaks a later cuMemAlloc_v2. Candidates, in order:
the q source buffer in deq_bf16 is not freed on the success path; the device pool's size classes fragment; or a
Vyb `freedom` block nested inside many calls misbehaves. Next step is to count live device bytes across the 19 deqs
rather than guess.

STATUS AFTER THE REORDER: the stage completes, and the NEXT setup step fails: "CHAIN_FAIL had_hoist". That is a
different call (had_hoist(fhgen)) and may be a consequence of the reordered declarations, so it must be checked
before it is believed.

## COORDINATION NOTE — two agents, one pair lock (2026-11-29 evening)

Pair jobs with tags `bfix`, `bfix2`, `bfix3`, `bfix4` were launched by something other than this session and repeatedly
held /tmp/vybforge_tppair.lock, aborting this session's runs. Two consequences worth recording:

1. The `bfix*` logs contain THIS tree's messages (`MOEB_FAIL down len=0`, `BDFAIL dtoh rc=700`), so they were running with
   P6_MOE_BATCH=1. DO NOT DO THAT: the batched path corrupts the CUDA context when the down projection fails, so the
   per-expert fallback dies too and the run reports a cascade rather than the single real failure. Keep it at the default 0.
2. Any timing or chain result must name the tree state that produced it. This session's last verified numbers are from
   commit b9783e5's tree; everything after that (b9783e5..ebaa8f1) is compiled but NOT cluster-gated, because the lock was
   never free long enough.

What IS gated and safe to quote:
   chain 9b68b010ba0556 at 45x2 DIGEST=1 (STEP 175 default), 8,067 ms/token best, rsmiss=0 at 71 GB resident.

What is NOT gated:
   the MTP ape/gate shape fix (ebaa8f1) -- compiled only
   the batched MoE pre-reserve (0d6e2f6) -- compiled only, and the down projection still fails inside its kernels

### Why runs kept vanishing (confirmed 19:15)

    ./scripts/tp_rank.sh: line 146: 3074424 Killed     <- right after "glm_serve listening on 18660"

`tp_pair.sh` calls `cleanup_ranks` at the START of every job, and cleanup_ranks kills tp_rank processes on BOTH
nodes unconditionally. The flock only prevents two jobs from running at once -- it does not stop the NEXT job's
startup from SIGKILLing ranks that are already mid-fill. So any run that overlaps another agent's job dies silently
at the point we were about to measure (mtp45c was killed during its 82 GB fill, right after the MTP head's gate
condition nlay=45 skip_mtp=0 was finally satisfied).

Consequence: the MTP head at 45 layers is UNTESTED and must be measured in a window with no other pair jobs at all.
The per-tag remote logs (4283885) keep such a run attributable when it does happen.
