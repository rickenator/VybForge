# PORT START HERE — GLM-5.3 TF decode port

## HANDOFF (state at STEP 106) — READ THIS FIRST

THE PAIR WITH FULL COVERAGE IS THE DEFAULT-SHAPED CONFIGURATION AND IT IS GATED. 71 GB of owned experts resident
per rank, rshit=100%, no fill, both ranks agreeing to ~10 ms, numerics 4.79e-14 against the single reference.

    steady decode step   ~4.4-6.1 s (best measured window)     vs 45.5 s baseline at the start of this work
    gate: TP_PAIR_GATE PASS, 0 argmax mismatches, chains rank0 == rank1

THREE OPTIMISATIONS LANDED SINCE STEP 97, ALL BEHIND KNOBS AND ALL GATED (none is a default yet):
    VYBFORGE_ATTN_SPLIT=1   attention of layer n on rank n%world, exact exchange   EXACT but NEUTRAL (STEP 112-113) -> keep off
    VYBFORGE_SH_SPLIT=1     same for the shared expert                            exact, halves less, not worth it
    VYBFORGE_OWNER_FILE     census-balanced expert ownership (STEP 100-101)       NEGATIVE, 1.9x slower
    VYBFORGE_VRAM_GB=78     the coverage fix that this whole workstream was for    KEEP: it is the win

REPRODUCE:
    VRAM_GB=78 P6_BF16_ATTN=1 P6_BFCACHE_GB=16 DIGEST=0 SERVE_DUMP=0 \
      GX_DIR=/srv/models/glm53-checkpoint bash scripts/tp_pair.sh pair 45 6 <stamp>
    # A/B arms: OUT=/tmp/x.txt bash scripts/pair_ab.sh P1 S1 H1 B1 B2 H2 S2 P2   (P control, S attn, H shared, B both)
    # gate:  MODE=single with the same stamp at VRAM_GB=0, then MODE=gate (or tp_gate.py against a saved reference)
    ONE PAIR JOB AT A TIME (flock inside tp_pair.sh); stage EVERY module to BOTH nodes.

MEASUREMENT LAW LEARNED THIS SESSION (cost: a wasted 8-leg run): the box moved **1.9x on an identical control
inside 35 minutes** (18.4 s -> 9.9 s -> 18.4 s). Bracket every treated leg with a control on BOTH sides in the
SAME window and discard any leg whose bracket disagrees by more than ~15%. Absolute step times across hours are
meaningless; only the last step of a same-window pair is admissible.

OPEN ANOMALY (recorded, do not mistake for a regression): under ATTN_SPLIT the `SEC moexpert` ids differ from the
parity run on all 42 layers while the logits (0.0e+00 to the single reference) and the `x` chain aggregate are
identical. Different routing cannot produce identical logits, so the PRINT is the artefact (the skipping rank logs
ids from a buffer the exchange has overwritten). Per-expert counters under the split are therefore unreliable;
step times and the gate are not. Fix the print before trusting any routed-expert count under a split.

NEXT TARGET (engine, bounded): the ~140 MB/step RSS growth is now ATTRIBUTED -- 65% of the per-layer allocation
activity is in the attention site (stageS->attn mean +6.0 MB/layer), 37% in the FFN tail, 14% in the weight staging,
against a net drift of ~3 MB/layer. It is transient-buffer churn, not a single leak (STEP 134b), and it adds ~2.8 GB
over a 20-step run on a box where the slab owns 40-71 GB by design. A per-allocation trace is the only next step. Five eliminations (STEP 133): not strings (plateau), not the
pool (0-2.6 MB), not glibc retention (malloc_trim/arena knobs barely move it), not loop-scoped Vec locals (isolate
saturates). ~3.3 MB per layer of something rebuilt per layer. Next probe: RSS per LAYER inside one step, to see
whether the jump is KDA-, DSA- or dense-layer specific.
DONE (Vyb compiler, gated): VEC<UINT8> OWNERSHIP. A byte Vec returned by io.read_bytes_at is never reclaimed when
it is consumed through a `match` binding: 300 x 12.6 MB reads grow RSS by one buffer per call (two with pool
retention off), while the same Vec built with push saturates and `upload_bytes` into a real device buffer is flat.
The single reclaim site is cgen_ownership.cpp:483 and it is gated on a VARIABLE's recorded AST type, which a match
binding is not. Fix that, then re-wire the fill to gx_read_bytes/upload_bytes (STEP 125, already written and staged).

FORMER FIRST TARGET (still a rule violation, but downstream of the above): THE LEAK. RSS grows ~150 MB per step (+3.6 MB per layer) and the
step time doubles over the same 8 steps; every compartment slows together, there is no disk I/O, the CPU is at max
frequency and the GPU idles at 4.5 W. That is a host-side retention problem, and the standing rule says it is fixed
before anything else is measured. `RSS step<t> n=<layer>` is the instrument; a flat series is the proof.
WITHDRAWN (STEP 122): the 3.3 MB/layer size arithmetic was a coincidence. Minimal probes show borrowed Vecs (Int and
String) and by-value Vecs are all FLAT; only a RETURNED Vec grows RSS, and that saturates as the runtime's
large-block pool recycles (8 GiB cap). In-engine counters: retained_pool 0-4 MB (not the grower), live strings
+310,000 entries / +24 MB per run (~2.7 MB/step), and the remaining ~147 MB/step is ordinary heap (arena growth from
varied-size malloc/free). Two tests to pick between them: malloc_trim(0) once per step, and measuring the string
registry's scan cost as `cap` grows (262k -> 1.05M buckets).
STRING GROWTH: real (+312k live strings per 4 steps, ~1,737 per layer, all <1KB, slab-independent) but FOUR minimal
probes could NOT reproduce it (borrowed Vec<String>, by-value Vec, locally built+discarded Vec<String> at 1,000x,
plain concat churn -- all leave live=0). So it is engine-side retention, not a runtime leak proven yet.
DONE (STEP 124): the prefix histogram exists in Vyb (commit 738e502e) and names the families: ~117k tensor names
(`model.language_m...`), ~71k absolute paths (`/srv/models/glm5...`), ~168k spread over >96 prefixes, and a clean
42-per-step family of Strings holding RAW BINARY (one per LAYER, with digests off). That last family is the sharpest
lead -- find what marshals a buffer into a String per layer and keeps it. Also fixed on the Sparks: parser.hpp's
Catch2 include (a v2 host could not build the compiler), and righty's missing libnccl dlopen.

CORRECTED (STEP 120): GPU clock state -- the 208 MHz reading is a SYMPTOM of the idle GPU, not a cause. Low priority.

FORMER NEXT TARGET (now second): GPU CLOCK STATE. Mid-decode the GPU sits at 208 MHz of a 3,003 MHz ceiling at 1.4%
utilisation (CPU at max freq, load 0.5, no disk I/O: rd_bytes rises exactly 12 KB/step). A step is 3,500 tiny syncs,
so the clock governor never boosts -- and a 208 MHz GPU is an order of magnitude slower than a 3,003 MHz one. The
same binary may simply be running against an idling GPU. TEST: `sudo -n nvidia-smi -lgc 2100,2411` on both nodes
(needs root; the account has no passwordless sudo for it) then repeat an 8-step pair run. If the step drops, every
absolute number in TOKEN-BUDGET.md is a number from an idle-clocked GPU.

NEXT TARGET (structural, in progress): BATCHED DECODE. `VYBFORGE_DECODE_R` is in and the DEFAULT path is verified
unchanged (chain 9b68b010). R=4 faults at layer 0 with rc=700 -- see STEP 117 for the three places the row
bookkeeping assumes one row per step. Start with `DECODE_R=2 pair 6 2` to find the faulting site fast.
The port pays ~3,500 syncs per STEP, so this is the only remaining lever with a factor of R in it.

NEXT TARGETS, in order:
  0. DONE (STEP 112-113): ATTN_SPLIT is exact (x aggregate bit-identical, logits 0.0e+00 three ways) and neutral in
     speed at decode shape. Both splits are closed. The RTDG instrument's cross-run comparison is the open
     instrumentation bug (it disagreed with a bit-identical x aggregate) -- fix it before quoting router inputs.
  1. ATTENTION SPLIT: closed, no further work
  1b. DESYNC: CLOSED as a non-defect (STEP 114). Per-layer arrival stamps show the ranks within 70 ms of each other
      at every boundary; the 1.6 s of "extra cost" on one rank is barrier idle, and WHICH rank is slow flips between
      steps. Do not chase it in code -- it is the box. in a stable window or at R=1 (production decode: the exchange is 25 KB/layer instead of
     2.6 MB), then decide whether it ships as a default. It is already exact; only the size of the win is unknown.
  2. The desync itself: the same work costs 2.1x more on one rank (attention 2,037 vs 4,322 ms with no split, and
     the shared window 5,289 vs 322 ms). Splitting halves it; nothing has yet explained WHY two equal nodes differ.
     A per-layer arrival-time stamp on both ranks is the instrument that would answer it.
  3. tiles-into-mma / graph replay: CLOSED as measured dead ends (STEP 115). The decode step is 0.023 TFLOP over
     4.8 s = ~4.8 GFLOPS (0.02% of peak) so there is no compute to accelerate, and 4,419 launches at ~3 us is 0.3%
     of the step so there is no launch overhead to capture. The step is ~4,400 tiny kernels in ONE serial stream,
     ~1.1 ms each, 99.7% of which is waiting. The live options are (A) stream overlap, (B) kernel fusion, and
     (C) serving-layer batching -- in that order.
     (A) IS NOW ALSO CLOSED (STEP 116): the GPU is idle 98.6% of the run (mean utilisation 1.4%, 0/700 samples
     above 50%), so there is no queue to overlap. The time is in `sync()`: 0.15 ms/sync in the early steps,
     1.2 ms/sync from step 5 on, with the SAME sync count -- the node's GPU memory performance decays during a run
     and the ~3,500 syncs expose it. The port's honest steady state is its EARLY steps (~4 s/step).

## HANDOFF (state at STEP 97) — superseded, kept for the reproduce commands


THE PAIR WITH FULL COVERAGE WORKS AND IS GATED. This is the architecture the goal is written around, and the
memory/coverage problem the project was created for is CLOSED.

    lefty + righty, VRAM_GB=78 each -> VRAM_READY gb=71 per rank (every owned expert trellis resident)
    steady decode step   rank0 4.42-4.59 s   rank1 4.42-4.58 s   (agree to ~10 ms), FLAT with token count
                         single node streaming (VRAM_GB=0)        21.6 s          -> 4.7x
    rshit=100% of used groups, rsmiss=0, vffill=0 -- there is nothing left to fill
    gate: TP_PAIR_GATE PASS, 90 layer rows, 57 bit-identical, worst rel dev 4.79e-14 (tol 1e-6)
          chains: single md5 9c48a63c (unchanged baseline), rank0 == rank1 md5 9b68b010

REPRODUCE (each run needs ~2 min staging + 1-2 min fill per rank):
    VRAM_GB=78 P6_BF16_ATTN=1 P6_BFCACHE_GB=16 DIGEST=0 SERVE_DUMP=0 \
      GX_DIR=/srv/models/glm53-checkpoint bash scripts/tp_pair.sh pair 45 6 <stamp>
    # gate: run MODE=single with the same stamp and knobs at VRAM_GB=0, then MODE=gate
ONE PAIR JOB AT A TIME (tp_pair.sh now holds a flock; its cleanup kills both nodes' ranks by PID).
Stage EVERY module to BOTH nodes -- a stale native/tensor on lefty and an old cuda_binding.vyb there each cost a run.

WHERE THE TIME IS NOW: a 4.5 s step, dominated by attention (the windows that used to be hidden behind the fill).
The single-node ladder below (STEPS 87-96) still applies to the one-node shape and is the evidence for the knobs;
its absolute times are one-node numbers.

## HANDOFF (state at STEP 94) — superseded, kept for the one-node ladder

STEP 94 RE-BASED EVERY ABSOLUTE NUMBER IN THIS FILE. Three `dumps()` calls in the per-token prologue were
UNCONDITIONAL and cost 12.9 s of every decode step (44% of it); they ran in every timing leg regardless of
VYBFORGE_DIGEST. Gated like their siblings, the steady step is 8-14 s at 6 steps, not 29. The per-step deltas
of STEPS 87-93 were all measured inside one protocol, so their ORDERING stands; only the absolute floor moved.
Fresh, both arms dumps-gated, 6 steps, digests off:
    step      0     1      2      3      4      5     total
    vram=0  16.2   7.2   13.5   15.6   23.3   26.9   102.6 s
    16 GB   16.6   5.4    6.6    7.3    9.9   14.4    60.1 s   (-41.4% total, -46.5% at step 5)
Both arms still slow down with the token index (page cache); residency halves the growth rate too.
GREP THE SERVING PATH FOR ITS OWN INSTRUMENTATION BEFORE OPTIMISING ANYTHING ELSE.

STEADY-STATE DECODE IS -35% FROM BASELINE AND STILL CHAIN-IDENTICAL. Five changes have landed since the
residency question closed; each was measured at 6+ decode steps (the 2-step harness can see none of them) and
each moves the SAME knob set, all defaulted and plumbed:

    STEP 87  on-demand expert residency   VYBFORGE_VRAM_GB=16 VYBFORGE_VRAM_OD=1     45.5 -> 37 s
    STEP 88  projection operand = slab address   (VYBFORGE_VRAM_COPY=1 restores DtoD)  [free; structural]
    STEP 89  resident groups skip gx_resolve_tab (VYBFORGE_RFSKIP=0)                  -> 33.7 s
    STEP 90  absorbed kv_b device-resident/layer (VYBFORGE_UKMCACHE=0)                -> 30.0 s
    STEP 91  P6_HCACHE_GB=1 -- now the DEFAULT in the launchers                       -> 29.4 s
    STEP 93  KDA beta projection cached in smc (was deq'd every layer every token)   -> 29.1 s

  last-step floor per arm (one binary, 6+ steps, digests off): 45.0-45.9 / 36.2-38.0 / 33.7 / 30.0 / 29.4 / 29.1
  chain gates: 2 steps 286 lines md5 9c48a63c; 6 steps 670 lines md5 ba0687bb.

WHERE THE TIME IS NOW (steady step ~29.4 s):
  * attention ~9.6 s/step, of which DSA `p2dsa mix` is now 165 ms/layer (mx1 127 host + the rest) and KDA
    `preS` is 9.4 ms/layer; the KDA `stageS` (40 ms/layer of weight staging) and `p2attn`/`ATTN2` ~100 ms are
    untouched.
  * the on-demand fill ~4.9 s/step -- 70% of each token's groups are still new. Hit-rate problem (prefill
    warm-up / eviction / the pair), not host or kernel work.
  * expert path per layer: fill 116 + host 32 + loop 35 (projections 19). DONE as a host-work target.
  * IMPORTANT PLANNING FACT (STEP 92): ~half of the host-window time removed in 89-91 never reached the wall
    clock, because it overlapped queued GPU work. Counters in these preludes overstate wall-clock gains ~2x.

NEXT, in this order:
  1. RE-MEASURE THE LADDER under the dumps-gated protocol (the numbers above are the new reference): every
     step's share of the 8-14 s step has to be re-derived before another target is chosen. The instruments all
     still exist; nothing else needs building to do it.
  2. The fill hit rate (now the dominant term at 1.5-3.7 s/step): prefill warming, eviction, or the pair.
  3. The rest of attention with the new baseline: DSA mix mx1 127 ms/layer, KDA p2attn/ATTN2 ~100 ms/layer.
  4. Then EXL3 tiles into mma off the slab pointer, and graphs.
  DONE as targets: expert host work (88-89), KDA prelude (92), KDA weight staging (93), per-token prologue (94).

CHAIN GATES IN FORCE: 2 steps md5 9c48a63c (286 lines), 6 steps md5 ba0687bb (670 lines). Any change that
moves either is a numerics change, not a speed change.

MEASUREMENT RULES THAT COST TIME TO LEARN (all in TOKEN-BUDGET):
  * `nsteps` is not capped at 2 (step t decodes ids[20+t]; KV caches sv_CAPT=40) -- run 6-12 steps and quote the
    LAST step or the steady tail, never the run mean; one leg's early steps can be 3x the floor.
  * one job per node: ab_vram_od.sh now holds a flock, because measure_reads.sh kills every glm_serve per leg
    and an overlapping job destroyed two legs (rc=7 mid-run).
  * a knob lives in TWO env lists (measure_reads.sh AND tp_rank.sh); assert the ENGINE's own print, post-run
    (all engine init prints inside the /v1/generate handler, so a pre-run check aborts good legs).
  * a prelude timer that starts at function entry includes anything inserted above its window.
  * a second `share(all)` in a Vyb module suppresses the exports of everything after it (use `share(name)`).

## HANDOFF (state at STEP 90) — superseded, kept for the per-step tables

ATTENTION IS NOW THE TARGET, AND ITS DSA HALF IS ALREADY -57% (STEP 90). Three steps have landed since the
residency question closed, each chain-identical and each measured at 6 decode steps (the 2-step harness cannot
see any of them):

    STEP 88  projection operand = the slab address (VYBFORGE_VRAM_COPY=1 restores the old DtoD)  [free; a
             structural precondition for tiles-into-mma, not a speedup]
    STEP 89  resident-first: a fully resident group skips gx_resolve_tab   (VYBFORGE_RFSKIP=0)  -10.3% steady
    STEP 90  absorbed kv_b (ukm/uvm) device-resident per DSA layer        (VYBFORGE_UKMCACHE=0) -10.6% steady

Under one 6-step protocol (digests off, 16 GB slab, interleaved): baseline 221.1 s median -> on-demand 182.2 s
(-17.6%) -> +STEP 89 ~173 s -> +STEP 90 172.7 / 163.0 s. Steady per-step: baseline ~45.9 s -> 30.6 s.

WHERE THE TIME IS NOW (step 11 of the 12-step OD run, and the STEP 90 stamps):
  * attention  ~9.6 s/step.  DSA mix was 386 ms/layer x 11 = 4.2 s, now 165 ms x 11 = 1.8 s (mx1 68 is the
    whole remainder: per-layer host Vec rebuilds + 4 res_get_host calls). KDA mix 75 + proj 87 ms x 34 layers
    is untouched. `p2attn`/`ATTN2` add ~100 ms on each KDA layer.
  * the on-demand fill  ~4.9 s/step -- 70% of each token's groups are still new; that is the hit-rate problem
    (prefill warm-up / eviction / the pair), not host or kernel work.
  * expert path  fill 116 ms/layer + host ~32 + loop 35 (projections 19, resolve 1). This path is DONE: STEPS
    88-89 removed 3.8 s/step of resolve and the last copy; what is left is the fill's miss rate.
  * projections ~19 ms/layer (0.8 s/step): the smallest term, which is why an mma rewrite of the expert matvec
    has little headroom until attention and the hit rate move.

NEXT, in this order:
  1. mx1 (68 ms/layer, 0.75 s/step): the per-layer host Vec rebuilds and the four res_get_host calls in the DSA
     mix -- cache them per layer exactly as ukm/uvm now are.
  2. KDA attention (mix 75 + proj 87 ms x 34 layers ~ 5.4 s/step), with the existing mixRms/mixGemm/mixGlue/
     mixNorm split already instrumented -- read those before editing.
  3. the fill hit rate (prefill warm-up, eviction) or the pair for full coverage.
  4. Only after 1-3: EXL3 tiles into mma B fragments (the operand is already an address) and graphs.

CHAIN GATES IN FORCE: 2 steps md5 9c48a63c (286 lines), 6 steps md5 ba0687bb (670 lines). Any change that
moves either is a numerics change, not a speed change.

MEASUREMENT KNOBS: `nsteps` is NOT capped at 2 (step t decodes ids[20+t], KV caches sv_CAPT=40); anything
warm-up-dependent MUST be measured at 6+ steps, steady tail (steps 3-5) quoted, not the whole-run mean. A second
`share(all)` in a Vyb module suppresses the exports of everything after it (use `share(name)` after the body).
A prelude timer that starts at function entry includes whatever was inserted above its window -- STEP 89's
`pre=` was read as 128 ms of prelude when 116 of it was the fill.

## HANDOFF (state at STEP 87, then 27bba44) — superseded, kept for the measurement tables

ON-DEMAND RESIDENCY IS LANDED, GATED AND NOW FINISHED AS A LEVER (TOKEN-BUDGET STEP 87 + 88).
`vram_slab_experts` fills the slab for the experts a token routed to, once per layer, right after top-8
selection; `VYBFORGE_VRAM_GB=N VYBFORGE_VRAM_OD=1` turns it on, `OD=0` keeps the eager fill unchanged,
`VRAM_GB=0` (default) is untouched. The hit path now passes the SLAB ADDRESS as the projection's operand
(no DtoD into dQd); `VYBFORGE_VRAM_COPY=1` restores the copy for an A/B on one binary.
Chains are IDENTICAL to the landed baseline: 2 steps 286 lines md5 9c48a63c, 6 steps 670 lines md5 ba0687bb
(the pointer arm included).

WHAT IT MEASURED (carry these four numbers, and the correction to STEP 86 with them):
  * 2 decode steps: NO GAIN (median t1 20.8 s baseline vs 25.8 s at 12 GB, 10 vs 5 interleaved legs,
    spreads 1.5x/2.6x). A fill read costs what the miss it replaces costs -- same gx_read, same page cache --
    so only a SECOND read of the same group pays, and only 30% of step 1's groups were routed in step 0.
  * 6 decode steps, 16 GB: pooled over 3 baselines and 5 on-demand legs, median 221.1 -> 182.2 s = -17.6%
    (best-vs-best -22.3%, worst-vs-worst -5.0%); digests on, one leg per arm: 235.2 -> 178.0 s (-24.3%).
    The BASELINE degrades: after one token its weight page cache is gone (moekern read 4.1 -> 11.6 s/step).
  * 12 decode steps, 24 GB: 525.0 -> 398.7 s (-24.1%). Expert reads 0 ms/step (baseline 10.6-11.8 s/step),
    FFN 479 -> 301 ms/layer, attention unchanged. rshit=336/336 every step.
  * the union of routes does NOT saturate: ~95-195 new groups per step at step 11 (30% genuinely new), slab
    still growing at 22 of 24 GB, hit rate plateaus ~70%. The 4.2 GB "working set" is one token's snapshot.
  * "the projection is a pointer" is measurably FREE on this box (the DtoD was already 0 ms/layer): it is a
    structural precondition for tiles-into-mma, not a speedup. Do not re-litigate it as a timing knob.

=> RESIDENCY IS DONE, AND SO IS THE EXPERT PATH'S HOST WORK (STEP 89 removed the last big block: the name
   resolve, 3.8 s/step). The expert path per layer is now fill ~116 ms (real reads, 70% miss) + host ~32 ms +
   loop ~35 ms (projections 19). What is left at ~34 s/step is ATTENTION (DSA p2dsa mix 386 ms x 11 layers,
   KDA mix+proj ~160 ms x 34 = ~9.6 s/step together) and the fill's miss rate (~4.9 s/step). The earlier
   "~16 s the per-layer windows do not account for" was mostly the on-demand fill, which `SEC moestage pre=`
   silently includes -- stamp before attributing, as STEP 89's p1..p4 did.

NEXT STEP: attention is the largest block left (DSA `p2dsa mix` 386 ms on each of the 11 DSA layers; KDA
mix+proj ~160 ms on each of the 34), then the fill's 70% miss rate. The expert path's host work is now ~32
ms/layer (~1.3 s/step) and its projections ~19 ms/layer -- so an mma rewrite of the expert matvec has little
headroom until those two move. In order:
  1. attribute `p2dsa mix` (386 ms/layer, 11 layers, 4.2 s/step) the same way `res` and `pre` were attributed
     -- stamps before an edit, never a guess.
  2. the KDA `mix`/`proj` pair (~160 ms/layer x 34) and the ~100 ms of p2attn/ATTN2 per KDA layer.
  3. raise the fill hit rate on one node (prefill warm-up, eviction) or take the pair for full coverage.
  4. Only after 1-3: EXL3 tiles into mma B fragments (the operand is already an address) and graphs.

MEASUREMENT KNOBS THAT MATTER NOW: `nsteps` is NOT capped at 2 -- step t decodes `ids.get(20+t)` and the KV
caches are sv_CAPT=40, so pass 20+n ids (measure_reads.sh carries 40) and 6-12 steps work; anything
warm-up-dependent MUST be measured at 6+ steps. A second `share(all)` in a Vyb module suppresses the exports
of everything after it (use `share(name)` after the body). The 2-step t1 is a cold-cache number, not a
serving number.

## HANDOFF (state at STEP 87, then 27bba44) — superseded, kept for the measurement tables

ON-DEMAND RESIDENCY IS LANDED AND GATED (TOKEN-BUDGET STEP 87). `vram_slab_experts` fills the slab for the
experts a token routed to, once per layer, right after top-8 selection; `VYBFORGE_VRAM_GB=N VYBFORGE_VRAM_OD=1`
turns it on, `OD=0` keeps the eager fill unchanged, `VRAM_GB=0` (default) is untouched. Chain is IDENTICAL to
the landed baseline (2 steps: 286 lines md5 9c48a63c; 6 steps: 670 lines md5 ba0687bb both arms).

WHAT IT MEASURED (the number to carry forward, and it corrects STEP 86):
  * at 2 decode steps: NO GAIN (median t1 20.8 s baseline vs 25.8 s at 12 GB, 10 vs 5 interleaved legs,
    spreads 1.5x/2.6x). A fill read costs what the miss it replaces costs -- same gx_read, same page cache --
    so only a SECOND read of the same group pays, and only 30% of step 1's groups were routed in step 0.
  * the working set is not the next token's: 70% of groups are new per step; the union grows ~3.1x in 6 tokens
    (~15 GB of slab for 6 steps), so the hit rate climbs 0 -> 63% instead of jumping to 1.
  * at 6 decode steps it pays: 210.7 -> 182.2 s (-13.5%, digests off) and 235.2 -> 178.0 s (-24.3%, digests on).
    The BASELINE is what changes: after one token its weight page cache is gone and it reads 4.3 GB of different
    experts per step (moekern read 4.1 -> 11.6 s/step, read_bytes 3.47 GB from storage); the on-demand arm keeps
    read at ~0 and pays only for new groups (vffill 336,235,190,143,167,123).
  => residency on this box does not speed up a warm step; it stops the step getting 2.5x slower. It earns its
     space only against reads that are expensive.

NEXT STEP, in this order (STEP 87's "what that means"):
  1. make the slab pointer the operand: tiles decoded in place, no per-projection DtoD copy into dQd. That is
     "the projection is a pointer", and it makes the gain proportional to the hit rate (63% at step 5, 16 GB).
  2. raise the hit rate: fill during PREFILL (free -- prefill reads those groups anyway) and add eviction over
     routed groups. Full coverage of the churn needs 163 GB, i.e. the pair.
  3. never value this mechanism on a 2-step run; 6 steps minimum, with both arms' chains compared (there is no
     recorded 6-step baseline, so the 6-step gate is arm-vs-arm).

MEASUREMENT KNOBS THAT MATTER NOW: `nsteps` is NOT capped at 2 -- step t decodes `ids.get(20+t)` and the KV
caches are sv_CAPT=40, so pass 20+n ids (measure_reads.sh defaults to 27 ids) and 6+ steps work. A second
`share(all)` in a Vyb module suppresses the exports of everything after it (use `share(name)` after the body).

## HANDOFF (state at 27bba44) — superseded by the section above, kept for the measurement table

DECISION TAKEN: Rick chose OPTION 1, the TF-shaped restructure (resident weights -> tiles into mma -> graph
replay -> multi-token windows), over the incremental tuning route. STEP 83 in TOKEN-BUDGET records why the
incremental route cannot reach the goal: host work is ~8 ms per expert projection against ~20 us needed.

WHERE THE STEP GOES (all measured on the current build; `P6_EVT=1` events are healthy, rcc=rcr=rce=0):

    step t1              16.9-43 s depending on page-cache state   (target 22.2 ms)
    expert block         139-411 ms/layer = 6-18 s/step; router 24, shared 5
      of which kernels   xhat 14 + mvn 722 + yhat 12 + prep 430  (ms per STEP, 1,080 projections)
      of which reads     ~2.4 s/step (readMs, timer inside gx_read; box does 25 GB/s warm)
    GPU wait (syncMs)    642-1,004 ms/step
    launches             7,641 at ~2 us = ~15 ms
    all GEMM paths       32 GFLOP total = ~20 ms
    t1 ~= 2,600 + 88 x experts_ms   (five legs, one binary — quote `experts` with every `t1`)

THE ONE THING TO DO NEXT (DONE in STEP 87 -- `vram_slab_experts` exists and is gated; see the section at the
top of this file for what it measured): `vram_slab_experts(layer, routed_ids)` in glm_engine + its call site in glm_serve.
The resident expert path EXISTS and, as of STEP 85, EXECUTES for the first time (rshit=78/336) and is
CHAIN-IDENTICAL (MATCH). It was dead code because the slab only builds when VYBFORGE_VRAM_GB > 0 and every run
had passed `45 2 0`. The slab (`vram_slab_layer`) spreads a global budget across ALL 45x288 = 12,960 groups
(~2.5 MB each at 32 GB = partial slabs = 23% coverage); uniform full coverage needs 163.1 GB, which is why the
goal is the pair. Fixed shape: one run's working set is 336 groups x ~12.6 MB = 4.2 GB, so 8-16 GB of
ON-DEMAND device residency covers 100% of what a token routes to. Fill at routing time through the proven
`bfch`-style table -- NOT the host `ech` cache (HARMFUL, STEP 70) and NOT a new main-scope Vec (three failures).

GATES for that edit: `rshit` -> `rshit+rsmiss`, `experts` DOWN at matched cache state, `readMs` down,
chain MATCH. Report `rshit`, `experts`, `readMs` and `t1` together; the slab competes with page cache on a
unified-memory box, so arms must be interleaved (STEP 86: t1 moved 16.9 -> 43.1 s from eviction alone).

TRAPS THAT COST TIME THIS SESSION (all in TOKEN-BUDGET):
  * cross-module knob assignment is a NO-OP in Vyb (STEP 78) -- imported globals are COPIES; use a setter in the
    owning module, and prove a knob is on by its COUNTER, never by the TP_RANK_ENV echo.
  * `loc(global)` inside `freedom` does not write storage a later read sees (STEP 80) -- the event handle
    problem; use a host buffer + `at(from<loc<Int>>(p))`.
  * "Killed" in a tp_rank.sh line is the harness reaping by PID (STEP 76); the real death signal is a missing
    SEC STEP / chain file. OOM kills do happen at prefill when page cache is full (drop it: sudo works).
  * measure_reads.sh stages EVERY imported module -- a fix in native/tensor or native/torchload that is not
    staged silently never runs; and Vyb's cuda_binding lives in the Vyb checkout on the node, rsync it.
  * a `#` comment inside a backslash-continued env list in tp_rank.sh swallows the rest of the command.
  * cold vs warm page cache moves `experts` 139 -> 424 (STEP 74): no comparison is valid across cache states.

INSTRUMENTS IN THE TREE (all chain-neutral, all documented): `readMs` (inside gx_read), `syncs/syncMs`,
`f64tflop/bf16tflop/gemmn/gemmTflop`, the event pair `xhat/mvn/yhat/prep` (P6_EVT=1), `rshit/rsmiss`,
`GX_SHORT/GX_FAIL`, `TZ_SHORT/TZ_FAIL`, `P6_MOEDET` determinism self-check, `SEC_MOE2` router/experts/shared.

DEFECTS FIXED THIS SESSION (verified neutral): short reads returned as tensors in gx_read/gx_read_at/tz_read;
unchecked HtoD in fused_proj; unchecked DtoH in bulk_dtoh (silently all-zero); arena alloc failure now aborts.

## The number It is the distillation of a long session in which most of the work was
finding out which counters and which sites were lying. Everything here is measured, and the dead ends are
listed so they are not re-explored.

## The number

    goal    22.2 ms/token   (>=45 tok/s single stream, pair)
    now     17,540 ms/token steady state (t=1), range 17.10-17.98, spread 5.2%   [STEP 57]
            effective 247 MB/s (4.34 GB/step) against TF's 208-220 GB/s
            step 0 is 21.29 s and reproducible to 0.08% -- it carries the one-time fill (~4.2 s)
    TF      57 ms/step on this EXL3 checkpoint, 43.8 tok/s greedy = 57 ms x ~2.5 tokens/window

RETRACTED: the paragraph below (STEPS 63-65) rests on a 2000x units error of mine -- the token's arithmetic
is ~32 GFLOP, not 37 TFLOP, and the step time is the 4.24 GB of expert weight read at 208 MB/s (= 20.4 s,
exactly). See TOKEN-BUDGET STEP 66. THE GAP IS BANDWIDTH/PLACEMENT: 22.2 ms/token needs 191 GB/s, i.e. the
experts RESIDENT in unified memory (163.1 GB of 4-bit tiles fits the pair's 242 GB), sharded lefty+righty.
The text below is kept only as the record of the wrong turn.

We are ~790x off, and as of STEP 63 THE GAP IS NOT I/O AND NOT LAUNCHES -- it is FP64 ARITHMETIC. Measured
with an instrumented sync() (whole-step accounting, first time): syncs=7,208 at syncMs=695 (3% of the step),
7,641 launches (~0.7 s), reads 4.24 GB/step through BUFFERED reads (no O_DIRECT in the runtime) that the page
cache already serves -- which is why every read-side fix (ecache, residency, dqres) measured null on wall
clock.

The step is arithmetic at fp64 peak: 8 experts x 3 projections x (4096x2048 = 34.4 GFLOP) = 825 GFLOP/layer,
37 TFLOP/token; the measured 174 ms/layer for exactly those 24 matvecs is 7.25 ms each = 1.8 TFLOPS, which is
GB10's fp64 rate, at peak. 37 TFLOP at that rate MUST take ~20 s. Every projection dequantises 4-bit weights
into f64 matrices (~68 GB of f64 material per token) and multiplies in f64.

THEREFORE: bf16 tensor-core matvecs are worth more than every other item combined (same 37 TFLOP is ~0.15 s at
bf16 peak, ~1.5 s at 10%). Priority order is now:
  1. bf16 matvec on the EXPERT path (4-bit trellis decoded into bf16 tiles fed to mma) -- 174 ms/layer
  2. bf16 on the ATTENTION path -- 208 ms/layer, the single largest block; audit why it is not already mm_bf16
     (bfOn=1 and 416 tensors resident, so a 127 ms KDA prelude means something is still on the f64 path)
  3. grouped expert kernels, CUDA graphs (~0.7 s of 20.5 s -- LAST, not next), drafting

MEASUREMENT DISCIPLINE (learned the hard way; see the gates section below): the timing clock was wrong
until 7c7e482, so every PER-LAYER number measured before it is suspect while step totals are sound; the
harness cannot warm up (one request per process) and has exactly two decode steps, so quote t=1.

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

## The 276 per-step deqs, ATTRIBUTED PER SITE (resolved 2026-11-26, commit 0d27c1f)

The shape histogram below was resolved by tagging each region before its deq (`dq_tag`) and slicing the
log between the two `SEC STEP` markers. Warm step, 45 layers/2 steps, one run:

    93  tg=22 n=8388608   shared-expert gate/up/down, KDA layers only  <-- bf16_map_dev never hit
    42  tg=21 n=1179648   router (moe_tail_step:4975 area)
    42  tg=20 n=393216    hc_ffn_fn (moe_tail_step, first deq)
    42  tg=20 n=4096      post_attention_layernorm (moe_tail_step)
    34  tg=30 n=262144    b_proj, KDA decode branch
    11  tg=10 n=393216    DSA inline hc_attn_fn (glm_serve:1509) -- looked up key 0, never filled
    11  tg=10 n=16777216  DSA kv_b_proj (glm_serve:1549)
     1  tg=22 n=4096      one small vector in the shared-expert region

`tg=50` (dsa_attn_site_c) and `tg=60` (kda_attn_site_c) fire 88 and 748 times in PREFILL and **zero times
inside a step window**. So the earlier "the 276 are the engine tail fns at 2898/2915/3079/3086/3208/3225-
3229" was WRONG for decode: those eight sites are prefill-only and are untouched by any decode-port item.

**Why the shared expert missed 93 times while the DSA layers hit:** the KDA layer want-list has 23 entries,
so its `GxLoc` has no slots 24-26 at all; `bf16_map_dev(..., gt, 24)` read an empty String and returned 0
every layer. The 11 DSA layers (27-entry want-list) hit and took the bf16 consumer. That asymmetry, not a
cache or budget bug, was the largest single block of per-step dequantising.

## What landed for item 1 (commit 0d27c1f)

`deq_cached(faddr, onc, ch, st, key, lg, slot, n, z)` in glm_engine: `bf16_map_dev` first, then
`deq_bf16_res` on a hit (same kernel and n/z -> bit-identical f64, no read, no upload), else the plain
read+upload path. Wired at the eight measured decode sites, with new per-(layer,tensor) keys:

    43 hc_attn_fn   44 hc_ffn_fn   45 post_attn_ln   46 b_proj   47 router
    34 kv_b_proj    31/32/33 shared expert (f64 path)

The shared expert's f64 fallback deliberately does NOT use keys 40/41/42: those are the mm_bf16 consumer
keys, and filling them would make the next layer's `vsh*` lookup hit and switch KDA layers from f64 to
bf16 mid-run -- a numerically-visible change (item 2), not an identity-preserving one.

Counters: `SEC KSTAT` now reports `dqread=` / `dqres=` as well as `deqs=`. `VYBFORGE_DEQ_RES=0` forces every
`deq_cached` site back to the read path (interleaved A/B, same binary; plumbed through `tp_rank.sh` and
`measure_reads.sh`, echoed as `dqres=` in `TP_RANK_ENV`).

Measured, 4 interleaved legs, CHAIN_OK x4, 232/232 digests IDENTICAL x4, rc=700 = 0 x4:

    arm on   dqread=1   dqres=275   reads/step 3403   stageS 10,635 | 7,053   steps 20.0/21.0 | 21.9/21.0
    arm off  dqread=276 dqres=0     reads/step 3678   stageS  8,849 | 9,047   steps 21.0/17.9 | 25.0/45.0

So the read path is gone from the step (exactly one fewer read per converted site) and **stageS and step
time do not separate from the spread**. No speedup is claimed: `read_bytes` was 0, so those reads were
page-cache hits, and every converted site still materialises the same f64 matrix. Device cost 11 -> 13 GB
of the 16 GB budget; a refusal falls back to the old path.

## Item 2 LANDED (commit follows): the shared expert's bf16 consumer, 31.2 -> 9.2 ms/layer

The section below says item 2 was measured and rejected. THAT WAS WRONG -- it was measured in gate mode
(digests on), where the within-arm spread is 2.5x, and through one aggregate window. Re-tested with digests
OFF, per-call stamps in both arms, three interleaved pairs:

    shared expert ms/layer   SHBF=1 (mm_bf16)   SHBF=0 (f64 deq + mm_host)
      total                  8.5 - 10.5         29.9 - 32.3
      of which the wait      0.3 - 0.4          27.0 - 29.5
    warm step t=1 (3 reps)   19.0/14.0/13.0     18.0/17.0/20.1   (means 15.34 vs 18.37 s)
    deqs 183 vs 309   dqread 1 vs 127   reads 4.34 vs 6.46 GB/step   rc700=0 x6

Claimed: -22 ms/layer x 42 = -0.92 s/step of f64 materialisation, 3/3 pairs, tight spreads. Not claimed: the
-16% step-time difference (larger than the window explains; on-arm spread 46%) -- directional only.

NEW DIGEST BASELINE: /tmp/baseline_shbf16.txt (286 lines, md5 9c48a63c..., identical across two gate legs).
This site is now on the bf16 side; identity-gated work still compares against /tmp/baseline_pre_pblock.txt.
Numerics: SHDELTA max-abs 1.30e-06 (one layer), 4e-08 typical. A/B arm: VYBFORGE_SHBF16=0.

## THE TIMING CLOCK WAS WRONG UNTIL 7c7e482 (read this before trusting any per-layer number)

`now_ms()` used to derive from `/proc/uptime` and disagreed with `time_mono_millis()` by 390-700 ms on some
layers while step totals agreed within 2%. It now delegates to the monotonic clock, so every window in
every module is trustworthy. Consequences:

- the "~915 ms FFN spikes", "bimodal layers", "first-touch spikes" and STEP 49's "580 ms gap" were the
  clock: on the monotonic clock the same run has ZERO layers above 500 ms (max 368, mean ffn 207).
- step totals and any aggregate spanning a step were never affected (2% agreement).
- distrust every PER-LAYER number measured before 7c7e482; keep the step totals.

FIRST TRUSTWORTHY DECOMPOSITION of the ~20.4 s step: per layer attn 208 ms + ffn 207 ms (~415 ms/layer
x 45); ffn = router 18 + experts 174 + shared 11; the wrapper is ~0 (call= 211 vs ffn 207). The two real
targets are the expert loop (174 ms/layer for 100 MB of packed weights = ~575 MB/s) and attention
(208 ms/layer).

## Closed avenues in the consumer-swap vein (measured, do not re-open)

- shared expert: LANDED (31.2 -> 9.2 ms/layer, the only proven win of this vein).
- router: opt-in, default off (VYBFORGE_MMBF16=1); 2/3 pairs favour it, spread beats effect in one.
- DSA kv_b_proj: 20 ms/layer total (dtoh 7-10, host transpose 11-12, alloc+htod 0-1) = 0.22 s/step.
  Converting it needs a 2.9 GB host cache of ukm/uvm or a device rewrite for ~1.4% of the step. CLOSED.
- Stamping rule that came out of all three: rank sites by a per-call stamp, never by f64 bytes
  materialised -- single-row decode is calls and waits, not bytes.
- hc_ffn_fn (N=24): opt-in (VYBFORGE_FNBF16=1), 1/3 pairs. Structurally not worth it -- mm_bf16 costs
  TEN launches at N=24 where deq+gemm cost two, so it trades a 3.1 MB f64 write for +3 launches.
  The same argument retires the hc_attn_fn twin (also N=24) BEFORE anyone ports it.
- Only WIDE-N consumer swaps pay (shared expert N=2048 is the one that landed).

## Router consumer swap: landed DEFAULT OFF (commit c6e712f)

Same mechanism as the shared expert, at the router (288 x 4096 bf16-native; its f64 matrix is 9.4 MB per
layer per token = 396 MB/step of writes). `VYBFORGE_MMBF16=1` enables it, `MMBF` defaults to 0.

    router ms/layer   on (mm_bf16)   off (f64)
      rep 1            13.01          24.73
      rep 2             9.45          19.29
      rep 3            24.08          14.13     <- this leg ran ~1.8x slower overall
      mean             15.51          19.38
    deqs 141 vs 183, launches 7767 vs 7641, rc700=0 x6, md5 stable per arm

Two pairs favour it by ~50%, one inverts in both windows at once, so the spread beats the effect in 1 of 3.
It is numerically visible (would re-baseline the chain), so it stays opt-in: the default build reproduces
the landed baseline byte-for-byte. Re-test when the box is quiet or after graphs shrink the step -- the
mechanism is not in doubt, only the timing evidence.

## (SUPERSEDED) Item 2 as first measured -- rejected in gate mode, re-tested and landed above

Item 2 was implemented and gated on 2026-11-26 (commit ee1e8e5 records the numbers): the KDA layers were
given the shared expert consumer the DSA layers already ran -- `w3` resolved into `gs`, keys 40/41/42
looked up through gs slots 0/1/2 instead of gt slots 24-26, `mm_bf16` on the hit. It removes 126
read-path dequantises per step (93 of them the KDA shared expert) and 126 reads, and the shared-expert
window did not move: 41.5 vs 42.0 ms/layer, step totals inside the spread. Numerics were fine (SHDELTA
max-abs 1.3e-06 at one layer, 4e-08 typical) -- it simply does not pay, so it is REVERTED. Do not redo it.

WHAT THAT MEASUREMENT MEANS: 41 ms/layer for three [1,4096]x[2048,4096] matmuls is ~25 MFLOP at ~0.6
GFLOP/s. The shared expert is per-call-overhead bound, like `mix` (104 ms for ~1 MFLOP). The remaining
decode cost is CALL COUNT and TRANSFER, not weights -- which is the STEP 4 finding, and it re-orders the
port: collapse calls (one params block per launch, then CUDA graphs per (rows, KDA parity)) before more
residency or kernel work.

The next diagnostic that pays is therefore local and cheap: stamp inside the shared-expert block
(sgate / sup / sact / shared / the frees) and inside `mix` (rms16384 / vfnA GEMM / hc_glue / rms4096) to
find which call carries the ~40 ms. If it is dtoh+free per call, graphs remove it; if it is one kernel,
that kernel is the target.

## Superseded attribution note (kept for the record)

The old shape-only histogram (STEP 35) and the `awk` recipe it suggested are what the tags above
implemented; keep using `dq_tag`-style region tags for any new site, they resolved in one run what three
shape-based inferences got wrong.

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

TIMING RUNS USE `VYBFORGE_DIGEST=0`. The chain digests are the gate's evidence, not the product's: with
them on the warm step measures 16.0-39.9 s (2.5x within-arm spread), with them off 19.9-24.0 s (1.2x), and
reads are bit-identical either way (4.34 GB/step, 3,403 reads). Gate on digests, TIME without them, and
report ms/token + effective MB/s + the spread together (STEP 43).

USE NSTEPS=2 AND REPORT **t=1** AS THE STEADY STATE. Step 0 pays the one-time flat-cache fill (SEC
stageS: 7,046 ms over the 34 KDA layers, deqs 1301 cold vs 183 warm); so every two-step number in this
file — every A/B included — carries ~3.5 s of amortised first-touch in its mean. NSTEPS=3 is impossible
(`tid = ids.get(20 + t)`, 22 ids) and a warm-up request is impossible too (the engine serves ONE request
per process and exits — measured, STEP 56). State the fill once, separately, and never quote mean(t0,t1)
as "the step".

## Harness traps that cost hours (all now fixed, do not regress them)

- THE DIGEST GATE HAS A ~8% FALSE-FAILURE RATE. 2 of the 24 runs that should reproduce the reference chain
  produced a SMALL difference (52 and 62 of 286 lines, MoE layers at step 1, ~1% deltas, counters
  unchanged, different layers each time). Reading rule: a small difference means RE-RUN before accusing the
  change; a large or structural difference (100+ lines, or a different line count) means the change did it.
  Accept a change only on repeated identical legs. Cause not yet found; the leading hypothesis is an
  uninitialised device read in the fused expert scratch (STEP 61).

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

## SUPERSEDED: "the 276 deqs are ENGINE-side" -- measured FALSE for decode

`BF16_ATTN on: budget_gb=16`, `BD_HIT=416` and `bfOn = 1` are all true, and every host consumer named here
does exist. But the inference that the per-step deqs therefore live in the engine tail functions is wrong:
per-region tags (see "The 276 per-step deqs, ATTRIBUTED PER SITE" above) show those eight lines fire only
in prefill -- `kda_attn_site_c` 748 times and `dsa_attn_site_c` 88 times before `SEC STEP t=0`, and ZERO
times inside either step window. The step's 276 are eight DIFFERENT sites (93 of them the shared expert on
KDA layers, whose `GxLoc` has no slots 24-26). Fixing the eight prefill lines would have moved the counter
by zero and cost another revert.

What survives from this section and is still worth knowing: the engine owns both halves of the TF pattern
(`bf16_map_dev` at ~418 and `mm_bf16` at ~809) and already uses them for the shared expert under keys
`layer*48+40/41/42` -- which is exactly why the DSA layers hit and the KDA layers could not.

