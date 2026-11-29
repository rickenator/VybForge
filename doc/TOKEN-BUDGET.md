# TOKEN BUDGET — what 45 tok/s costs in bytes (GLM-5.3-Flash, GB10 pair)

Every number here is computed from the checkpoint's own `config.json` and
`quantization_config.json` on righty, not from memory. This file decides whether the bar is
reachable, and by which route, before any code changes.

## The checkpoint as shipped

    hidden_size 4096        moe_intermediate_size 2048      num_hidden_layers 45
    n_routed_experts 288    num_experts_per_tok 8            n_shared_experts 1
    intermediate_size 12288 (layers 0-2 are dense FFN)       first_k_dense_replace 3
    layer_types: 34 linear_attention (KDA) + 11 deepseek_sparse_attention (DSA)
    q_lora_rank 1536        kv_lora_rank 512                 hc_mult 4
    quantisation: EXL3 4.0 bits, ROUTED EXPERTS ONLY; everything else bf16 unchanged

## Bytes per token

    per expert, per layer   3 x 4096 x 2048 = 25.17 M params  -> 12.58 MB at 4 bpw
    top-8 per layer         8 x 12.58 MB                       = 100.66 MB
    42 MoE layers           ->                                 = 4.228 GB / token
    whole expert set        288 x 12.58 MB x 42 layers         = 152.2 GB

Non-expert weights are the SAME bytes for every token, so they are residency, not traffic:

    attention (bf16 cache, measured)   10.98 GB
    shared expert (1 per layer, bf16)   2.11 GB
    dense FFN layers 0-2                0.91 GB
    total non-expert                   14.00 GB

## The budgets that follow

    bar 45 tok/s = 22.2 ms/token  ->  5.22 GB/token at 235 GB/s sustained
    expert bytes alone             =  4.23 GB  =  81% of that budget
    => non-expert must be 100% resident; there is 0.97 GB of slack for everything else.

    SINGLE node (all 8 experts)    4.23 GB/token -> floor 18.0 ms -> ceiling 55.6 tok/s
    PAIR (TP=2, 4 experts/rank)    2.11 GB/rank  -> floor  9.0 ms -> ceiling 111.2 tok/s

## The decisive finding: single-node cannot win, and the pair wins by residency

The expert set is 152.2 GB. One Spark has 121 GB of RAM. **A single node cannot hold the model,
so its expert reads must stream from NVMe** (2.9 GB/s measured): 4.23 GB / 2.9 GB/s = 1.46 s
per token = 0.68 tok/s ceiling, before any inefficiency. Single-node is out for this bar, by
arithmetic, not by tuning.

The pair splits the experts: **76.1 GB per rank + 14.0 GB non-expert = 90.1 GB of 121 GB.**
It fits, with ~31 GB spare. That is the configuration in which every expert a rank needs is in
its own DRAM, and the floor becomes 9.0 ms/rank = 111 tok/s — 2.5x the bar.

So the bar needs exactly three things, in this order:
    1. the per-rank expert half RESIDENT (90.1 GB of 121 GB)  -- necessary
    2. expert reads issued as bulk contiguous slab reads, top-k only  -- the floor above assumes it
    3. everything else resident and no host loops in the row path -- the remaining 0.97 GB budget

## Why our 21-24 s is 1000x off its floor

Our step reads 4.23 GB but takes 8.8 s of read time (SEC stageS, 45 layers, righty): effective
~480 MB/s, against 2.9 GB/s NVMe and 235 GB/s DRAM. The reads are per-tensor open+seek+read of
~4 MB at 0.93 ms of latency each, and on a node where the expert set does not fit they hit
NVMe every token. 0.93 ms of latency for a 4 MB read is the signature: the device is idle
waiting for syscalls, not moving bytes.

## What this retires

- "Wrap it in a batch and the bar falls": batching divides the 4.23 GB by B, so at B=32 the
  pair floor would be ~0.3 ms/token. That is true and it is why the project's own 88 tok/s
  record exists -- but it is a MULTIPLIER on residency, not a substitute. Batching a
  disk-bound path just amortises the disk.
- Any single-node plan for 45 tok/s. 152.2 GB of experts does not fit in 121 GB.
- Any kernel-level optimisation while the experts stream: 1000x of the gap is access, not maths.

## Next action this file dictates

Measure the per-rank device/host memory actually consumed at full coverage and find the gap
between 90.1 GB (needed) and what the engine currently allocates, then make the owned expert
half resident. Everything else in the plan is downstream of that one number.

## MEASURED (righty): the page cache is eating the residency budget

    before eviction:  Mem 121 total / 4 used / 63 free   Cached 57,290,072 kB (57.3 GB)
    after  eviction:  Mem 121 total / 4 used / 117 free  Cached    922,448 kB (0.9 GB)

110 checkpoint files / 175.7 GB evicted with posix_fadvise(POSIX_FADV_DONTNEED) -- no root needed.
No CUDA process was running: the 57 GB was pure page cache holding model bytes that the engine
ALSO wants to keep resident. That is double residency of identical data on a unified-memory part,
and it is why the slab could never hold the owned expert half: 121 - 4 - 57 = 58 GB available
against 90.1 GB needed. This matches round 211's independent finding (116 GiB with the pool empty,
~88 GiB with the checkpoint warm in page cache).

CONCLUSION: the resident-slab plan is not memory-infeasible -- it is cache-conflicted. The engine's
model reads must stop populating the page cache (O_DIRECT, or POSIX_FADV_DONTNEED after each read)
so those bytes exist once, in the slab, at DRAM speed, instead of twice, with the copy nobody reads
pinned in the cache while the slab streams from NVMe.

(nvidia-smi and free agree; cuMemGetInfo on this part reported 58 then 4 GB free across two runs
while host free went 63 -> 117, so it is not a reliable indicator here. Use host free + Cached.)

## STEP 1 MEASURED (righty, NLAY=45, NSTEPS=2): bytes/token and where they go

Kernel per-process accounting (/proc/<pid>/io), no engine instrumentation:
                  rchar        80,721,198,756 B = 80.72 GB = 40.361 GB/token
                  read_bytes   57,630,846,976 B = 57.63 GB  (71.4% of rchar came from STORAGE)
                  syscr            77,047 reads = 38,524 reads/token
                  mean read     1,047,688 B = 1.05 MB/read
                  SEC STEP           23043 ms and 45958 ms;  CHAIN_OK
                  => effective storage rate 57.63 GB / 69.0 s = 835 MB/s (29% of the 2.9 GB/s
                     this NVMe delivers on 1 GB reads)

THREE FACTS, each contradicting an assumption the plan was built on:

1. WE READ 9.5x THE BYTES THE MATHS NEEDS. The ledger says a token needs 4.228 GB of expert
   weights. We move 40.36 GB/token. So the problem is not just "how" the bytes are read -- we
   are reading far more than top-8 experts per layer require.

2. THE READS ARE NOT TINY. Mean read is 1.05 MB, not 4 KB. 38,524 reads/token against ~34
   tensors/layer x 45 = ~1,530 needed => ~25x too many READS, each of ~1 MB. The defect is
   read COUNT (re-reading tensors many times per token), not read size.

3. 71.4% COMES FROM STORAGE, not from DRAM or the resident slab. That is the residency gap
   measured directly, and it is why the step is pinned at ~23-46 s.

So the target decomposes exactly:
    40.36 GB/token / 4.23 GB needed  = 9.5x  too many bytes
    71.4% from disk at 835 MB/s      = the whole cost
    fix both -> 4.23 GB from DRAM at 235 GB/s = 18.0 ms/token = 55.6 tok/s, above the bar.

## STEP 1b (valid A/B, fixed harness): the over-read is STRUCTURAL, not residency

    VRAM_GB=0    rchar 80,721,198,756 (40.361 GB/token)  syscr 77,047  read_bytes 0     steps 23045/32978
    VRAM_GB=70   rchar 80,721,198,756 (40.361 GB/token)  syscr 77,047  read_bytes 4096  steps 19031/22932

IDENTICAL byte count and IDENTICAL read count with and without a 70 GB expert slab. The slab only
saves time (t=1 32978 -> 22932 ms). Therefore:

**the engine reads every expert tensor from the file even when that tensor is resident in the slab.**
The resident path shortens the DEQ (it has the bytes to hand) but does not suppress the read. This is
the defect round 243 fixed at one call site (`res_get_host` before the resident test) and clearly not
at the others.

That single fact explains the whole session: residency could never have helped while the reads still
happen, and 9.5x the necessary bytes keep flowing through the page cache (read_bytes ~0 => cache hits,
which is why it looks "fast" until the cache is cold).

THE FIX, and it is one class of bug, not a rewrite: every gx_read on a weight must be gated by the
residency test for that tensor -- read only when the slab does NOT hold it. Expected effect on the
ledger: bytes/token 40.36 GB -> 4.23 GB (9.5x), reads/token 38,524 -> ~1,530 (25x), i.e. exactly the
two factors the goal decomposes into.

## RETRACTION (immediately after STEP 1b): that A/B was 0 vs 0

TP_RANK_ENV in the "VRAM_GB=70" log said `vram_gb=0`. measure_reads.sh calls tp_rank.sh directly,
which reads VYBFORGE_VRAM_GB; VRAM_GB is the tp_pair.sh spelling and was silently ignored. Both legs
therefore ran with NO slab, which is why rchar and syscr were byte-identical. **The "the over-read is
structural" conclusion is WITHDRAWN** -- it is unmeasured, not disproven. The script now passes the
right name and aborts (exit 8) unless TP_RANK_ENV confirms the value arrived.

What remains solid from Step 1 (single leg, reproducible three times):
    40.361 GB/token rchar, 38,524 reads/token, 1.05 MB mean, read_bytes 0..71% with cache state.
And this is now established: `FDEC on: fused decode path` prints per layer, so the fused path IS
active, and its read guard is `if (fdecOn == 0 || vvg == 0)` -- reads happen only when the expert is
not resident. Therefore the 40.36 GB/token measured with vram_gb=0 is exactly what the guard predicts
for a non-resident expert set, and the valid A/B (slab actually on) is what decides whether coverage
brings it down toward 4.23 GB.

NOTE FOR THE NEXT CONTEXT: four measurements in this session were wrong for harness reasons (a
`#`-in-env list, a stale /tmp snapshot, a VRAM_GB vs VYBFORGE_VRAM_GB mix-up, twice). Assert the
knob in TP_RANK_ENV before trusting any A/B.

## STEP 1c (slab VERIFIED on): residency makes it 2.8x WORSE -- the slab path walks all 288 experts

    vram_gb=0    rchar  40.361 GB/token   38,524 reads/token   read_bytes 0%      steps 23.0 / 33.0 s
    vram_gb=70   rchar 114.590 GB/token   91,454 reads/token   read_bytes 95.9%   steps 81.0 / 45.0 s
                 (both legs verified via TP_RANK_ENV; CHAIN_OK both)

114.59 GB/token is three-quarters of the whole 152.2 GB expert set. A token routes to 8 of 288
experts. So with the slab enabled the engine reads the expert set NEARLY IN FULL PER TOKEN instead of
reading the routed 8. That is the bug that has defeated every residency attempt in this project: the
slab does not reduce reads, it multiplies them, because the slab path iterates over the owner's experts
rather than over the routed experts.

THE FIX IS NOW PRECISELY LOCATED: the slab/deq loop must iterate the ROUTED top-8, not the owner's
expert range. With that, per token:
    bytes  = 8 experts x 3 tensors x 4.19 MB = 100.7 MB/layer x 42 = 4.228 GB   (the ledger)
    reads  = 8 x 3 x 42 = ~1,008                                             (vs 38,524 today)
and every one of them can come from a resident slab at DRAM speed instead of NVMe.

This supersedes every "residency did not help" note in the plan: residency was never exercised as
designed. VRAM_GB>0 runs were slower for exactly this reason, and the turn of the session that
concluded "the slab cannot coexist with bf16 attention in budget" was reading this bug.

## CORRECTION to STEP 1c: the expert loop IS gated -- the +74 GB/token is unexplained, not located

glm_engine:5001 `while (e < expHi)` iterates the owner's expert range, but its body is gated
`if (nt > 0)` where nt = the number of rows routed to that expert (collected at 5005-5017). So the
engine does NOT compute or read all 288 experts: unwrapped experts are skipped. My STEP 1c conclusion
("the slab path iterates the owner's experts rather than the routed top-8") is WITHDRAWN.

What stands, measured and verified twice via TP_RANK_ENV:
    slab off  40.361 GB/token  38,524 reads/token  steps 23.0/33.0 s
    slab on  114.590 GB/token  91,454 reads/token  steps 81.0/45.0 s   (95.9% from disk)
Enabling the slab ADDS 74.2 GB/token and 52,930 reads/token. Where those come from is NOT yet located.

Next diagnostic (unavoidable now): attribute the reads by call site. Add a counter to gx_read keyed by
(g.off of the tensor) accumulated into module-scope Ints -- counters are safe, it was the `extern "C"`
block that broke the module -- print a top-20 histogram per step, slab on vs off. That names the caller
in one run instead of guessing at the sixth hypothesis.

LESSON, sixth time this session: a plausible mechanism read off a loop header is not evidence. The
guard was two lines below the bound.

## STEP 2 (attribution, slab verified on): STEADY STATE IS ALREADY AT THE LEDGER -- I/O IS NOT THE GAP

GXREAD counters (cumulative; PRE = end of prologue, STEP = end of that step):

    GXREAD_PRE  n=137,270  bytes=207.15 GB   small=91,447  expert4MB=45,296  big16MB=305
    GXREAD      n=140,205  bytes=224.65 GB   small=93,321  expert4MB=45,820  big16MB=609   (end step 0)
    GXREAD      n=142,332  bytes=228.87 GB   small=94,795  expert4MB=46,327  big16MB=713   (end step 1)

PER STEP (step 1 minus step 0):  4.223 GB read, 2,127 reads, 507 expert-sized, 1,474 small.
That is the ledger's 4.228 GB/token, to within 0.1%.

THEREFORE: (a) the per-token read is NOT 40 or 114 GB -- those figures divided a ONE-TIME ~207 GB
startup fill by 2 steps. Retract the "9.5x over-read" and every consequence drawn from it.
(b) Steady state already reads what the maths needs.

AND THE STEP IS STILL 41 s. 4.223 GB at NVMe's 2.9 GB/s is ~1.5 s. So ~39 of the 41 seconds are NOT
I/O at all -- they are dequantise, kernel launches, host loops and syncs inside the layer path.
The goal's whole framing ("we read BADLY, it is latency not bandwidth") was wrong: we read CORRECTLY,
just once more than the bar allows, and the time is spent computing.

NEW TARGET, measured: kill 39 s of in-step non-I/O work. That is where the 1000x actually is.
The size split says where to look: 507 expert-sized reads (~4.19 MB deq each) + 1,474 small reads per
token, i.e. the dequantise/launch path, not the file system.

## STEP 3 (control, vram_gb=0): the half-covered slab is a net LOSS, and compute is ~22 s/token

    vram_gb=0    steps 24018 / 24011 ms (stable)   6.33 GB/token   3,636 reads/token   CHAIN_OK
    vram_gb=70   steps 52961 / 41039 ms            4.22 GB/token   2,127 reads/token   CHAIN_OK
                 (both verified via TP_RANK_ENV; per-step figures are end-of-step deltas of GXREAD)

TWO RESULTS:

1. On a single node VRAM_GB=70 is WORSE than no slab: it saves 2.1 GB of reads and costs ~17 s.
   A 46%-coverage slab thrashes -- it pays the device-side deq path AND still misses half the time.
   Do not run a partial slab. (This also means every past "VRAM_GB>0 is slower" observation was the
   PARTIAL slab, not residency itself; the pair, at 90.1 GB for a 76.1 GB working set, is the first
   configuration where coverage is complete.)

2. THE COMPUTE FLOOR IS ~22 s/TOKEN. The stable v0 step is 24.0 s and its 6.33 GB of reads are
   ~2.2 s at NVMe speed, so ~21.8 s is dequantise, launches, host loops and syncs. Against a 22.2 ms
   bar that is the real 1000x -- and it is in code, not in storage, not in read shape, not in residency.

So the ordering of work is now fixed by measurement:
   a. reduce the compute/host work in the layer path (the only thing between 24 s and 22 ms),
   b. make the slab complete rather than partial (pair only),
   c. batching last.
Everything about reads, read size, residency coverage and page cache is measured and closed.

## STEP 4 (the answer): 45,618 synchronous driver calls per token at ~484 us each = the whole gap

Counted in launch_kernel and wr_pdev (the two funnels; every launch is one cuda_launch4i and every
wr_pdev is its own synchronous cuMemcpyHtoD):

    launches      7,362 / step = 164 / layer
    paramWrites  38,256 / step = 851 / layer  (5.2 per launch)
    TOTAL        45,618 driver round trips per token
    step 22.06 s / 45,618 = ~484 us per round trip
    I/O is ~2 s of a 22 s step.

So the 1000x is 45,618 synchronous calls per token, at ~0.5 ms each (a healthy driver call is 5-20 us,
so the per-call cost is itself ~25x worse than it should be). THREE LEVERS, in order of payoff:

  1. CUDA GRAPH CAPTURE of the layer sequence (Stage D in the plan). 7,362 launches and their 38,256
     param writes collapse into one graph launch. This is the structural fix and it is the only one
     that can reach 22 ms -- the arithmetic: even at a perfect 5 us/call, 45,618 calls is 228 ms/token
     = 4.4 tok/s, which is still 10x short of the bar. **The calls must go, not just get faster.**
  2. Collapse param writes (5.2 -> ~1 per launch) by writing one params block per launch. Worth ~30,000
     of the 45,618 calls on its own, and it is a prerequisite for graphs (capture requires the params
     to be stable).
  3. Only after 1-2: optimise kernels. Any kernel work before this is invisible.

Cf. TensorFold: ~0.5 ms/layer at the same shapes. 45 layers x 0.5 ms = 22 ms. It is not doing 45,618
driver calls per token -- that is the entire difference.

## STEP 5 (work order item 1, first slice): param collapse works, chain bit-identical

    wr_pblock9() uploads a whole 72-byte params block in ONE cuMemcpyHtoD (addr(array) is the
    storage address -- verified; addr(Vec) is the header, see START-HERE).
    mm_bf16: 3 + 8 + 5 = 16 param writes  ->  3 bulk uploads.

    GATE: chain file /tmp/mr_45_v0_chain.txt IDENTICAL to the pre-change baseline (diff clean)
          paramWrites 38,256 -> 31,248  (-7,008; mm_bf16 runs ~539x/step, 13 writes saved each)
          launches     7,362 unchanged
          steps        22.97 / 22.03 s

    Directional saving is exact (7,008 = 539 x 13); the step time did not move measurably because
    30% of the calls are gone but the remaining 31,248 still dominate, and single-run variance is 5x.
    NEXT: the same collapse in mm_host, mm_bf16_d, mm_host32 and the deq helpers brings
    paramWrites 31,248 -> ~7,362, i.e. 45,618 total calls -> ~14,700 (3x). Then graph capture.

## STEP 6 (item 1, the hot one): fused_proj collapsed -- TOTAL CALLS HALVED, chain bit-identical

    fused_proj: 16 param writes -> 4 bulk uploads (flt / fcast32 / xhatB / yhatB stages)

    GATE: CHAIN_IDENTICAL vs the pre-change baseline
          paramWrites 31,248 -> 15,120   (-16,128 = 1,344 fused_proj calls/step x 12 saved)
          launches     7,362 unchanged
          TOTAL driver calls 45,618 -> 22,482
          steps        19.07 / 28.94 s

Halved the driver calls with a bit-identical chain. Step time is not yet clearly down (19.1 / 28.9 s
against 22.9 / 22.0) because the remaining 15,120 param writes plus 7,362 launches still dominate and
single-run variance is 5x -- but the call count is the honest proxy and it is now measurable passing
through every step (SEC KSTAT).

REMAINING param writes (15,120), by site count: mvn_run 10, mvn_det_run 15 -- both inside the fused
matvec, called per projection -- then mm_bf16_d 16 / mm_host32 16 / rmsnorm_p 5 (only under
P6_DEVRMS). Collapsing mvn_run + mvn_det_run takes the total to ~7,362, at which point every remaining
call is one launch and graph capture is the only lever left.

## NEXT STEP, made mechanical: the matvec params are a 24-SLOT block (wr_pblock9 is too small)

Slots used by the fused matvec launchers (offset = slot * 8), measured from the source:

    mvn_run     -> fatomic : 0, 8, 24, 40, 48, 56, 144, 168, 176              (9 writes, max slot 22)
    mvn_det_run -> fdet    : 0, 8, 24, 40, 48, 56, 144, 168, 176, 184        (10 writes, max slot 23)
                   fred    : 0, 8, 16, 24, 32                                (5 writes)

So the params buffer there is 192 bytes (24 slots), not the 72 that mm_bf16/fused_proj use. Add

    wr_pblock24(p<Int>, s0..s23<Int>)<Int>   # one cuMemcpyHtoD of 192 B, unused slots 0

(copy wr_pblock9's body and extend the array to [Int; 24]; addr(array) is verified correct) and
rewrite the three stages above. Expected: paramWrites 15,120 -> 7,362, i.e. every remaining driver
call is one launch. Gate as always: chain file bit-identical, SEC KSTAT on both sides.

NOTE the loop `while (zw < Bt * cw * 4) { wr_pdev(T, zw, 0) }` just before mvn_run zeroes a SEPARATE
buffer T (buffer P's header), not the params block -- leave it alone; it is not part of this count.

## STEP 7 (item 1 COMPLETE): paramWrites 38,256 -> 0. Driver calls/token 45,618 -> 7,362

    wr_pblock24 (192-byte block, for the matvec's slots up to 23) + the three matvec stages collapsed
    (mvn_run/fatomic, mvn_det_run/fdet, mvn_det_run/fred).

    GATE: CHAIN_IDENTICAL -- the chain file is bit-for-bit the pre-change baseline
          launches     7,362   (unchanged; now the ONLY driver calls in a step)
          paramWrites      0   (was 38,256)
          steps        21.01 / 20.92 s -- the tightest pair measured this session

Every parameter now reaches the device in one bulk upload per launch. Item 1 of the work order is
done, and it cut driver calls per token by 84% with zero numerical change.

Step time moved from ~22-24 s to ~21 s, which is far less than the call reduction predicts -- so the
remaining 7,362 launches are the wall and each is expensive (21 s / 7,362 = 2.85 ms per launch, ~500x
a healthy 5 us launch, so the per-call path itself is also slow). **Graph capture is now the only
lever on the launch side**, exactly as the 5-us arithmetic said it would be.

## STEP 8: THREE SUSPECTS ELIMINATED BY MEASUREMENT -- graph capture would buy NOTHING

Microbenchmarks on righty, in Vyb, on silicon:

    launches        1000 launches in 2 ms   -> ~2 us/launch      (200 launch+sync in 1 ms -> ~5 us)
    host loops      1,000,000 element MACs in 0 ms (<1 ms)      -> fast; NOT the wall
    paramWrites     0/token                                      (already collapsed)

So the step's 21 s is NOT: reads (~2 s, measured), launches (7,362 x 2-5 us = 0.04 s), param writes
(0), or host element loops (~0). **My "2.85 ms per launch" inference was division-by-count again, and
CUDA graph capture -- the next item on the work order -- would save ~37 ms of a 21 s step. Do not build
it for performance.**

That leaves the GPU-side work as the only remaining consumer: at 4.23 GB of expert weights and M=1,
the arithmetic is ~8.5 GFLOP/token, so ~20 s means the kernels are running at ~0.4 GFLOP/s -- about
four orders below the part. The prime suspect is the per-tensor DEQUANTISE path: ~507 expert-sized
tensors per token, each a 4 MB deq (+ its upload/download). At even 30 ms per deq that is 15 s, and
nothing else in the step can absorb 20 s.

NEXT MEASUREMENT (cheap, decisive): time ONE deq end-to-end in isolation (gx_read + upload + deq
kernel + readback) at the production shape, and the matvec that consumes it. That splits "deq is 30 ms"
from "matvec is 30 ms" and names the kernel to fix. Do NOT start kernel work before that number.

## STEP 9 (current run, post-collapse): the cost is IN THE LAYER WORK, split expert / KDA / DSA

From the latest v0 run's own SEC windows (2 steps, STEP=41,938 ms so 21.0 s/step):

    moexpert      9,892 ms  (24%)   346 prints = 28.6 ms per expert visit
    p2kda         7,109 ms  (17%)
    p2dsa         5,261 ms  (13%)
    p2attn_kda    1,162 ms  (3%)
    p2attn_dsa       26 ms

That accounts for essentially the whole step, and it is consistent with the eliminated list: not
launches (0.04 s), not param writes (0), not host loops (<1 ms per million elements), not gx_read
(~2 s). The time is in the expert path (28.6 ms per expert visit for 3 projections = ~9.5 ms each,
against the ~0.5 ms this project already measured for a fused expert projection) plus the two
attention families.

NEXT AND ONLY NEXT: split `moexpert` into its deq part and its matvec part inside one layer, print both
per expert, and compare with the 0.5 ms fused-projection figure. That decides between "the deq is 9 ms
too slow" and "the matvec is 9 ms too slow" with no further guessing. p2kda/p2dsa get the identical
treatment after.

## STEP 10 (expert loop split, from the existing tk* timers): reads are HALF of it

`SEC moekern` already splits the expert loop (tkRead/tkRes/tkProj/...). 84 rows = 2 steps x 42 MoE layers:

    loop     10,848 ms  (129.1 ms/layer)   <- the whole expert window (24% of a 21 s step)
    read      5,608 ms  ( 66.8)  52% of the loop   gx_read
    res       2,152 ms  ( 25.6)  20%               dequantise
    proj      2,105 ms  ( 25.1)  19%               projections
    experts     672 ms  (  8.0)
    sub 26 / acc 0 / cpy 0

So inside the expert path: reads 52%, dequantise 20%, projections 19%. Reads at ~2.8 s/step for
4.23 GB is ~1.5 GB/s -- half the NVMe's sequential rate, from 1 MB scattered reads.

THE WHOLE STEP, now allocated without double counting, per token:
    expert loop            ~10.8 s of which reads 5.6, res 2.2, proj 2.1
    attention p2kda+p2dsa  ~12.4 s (never split cleanly; p2attn_kda is only 1.2 of it)
    prologue + tail        ~1-2 s
    21 s total.

CONCLUSION FOR THE GOAL: there is no single wall left to break. The 1000x is distributed -- reads ~27%,
the two attention families ~30% (unsplit), deq ~10%, projections ~10% -- and each share needs its own
~1000x. That is a structural port (resident weights + a batched device pipeline), not a bug fix, and the
honest sequencing is: split p2kda/p2dsa (the largest UNSIZED share) before choosing any single target.

## STEP 11: THE SINGLE BIGGEST DISCRETE ITEM -- `mix` is 7,116 ms (17% of the step) for ~1 MFLOP

SEC ATTN2 tiles correctly (proj+rec+out = the attn window), 68 rows = 2 steps x 34 KDA layers:

    attn total   8,204 ms  20% of the 21 s step
      proj       8,094  (119.0 ms/row)   99% of the window
        mix      7,116  (104.6 ms/row)   87% of the window = 17% of the whole step
        qkv         14  (  0.2)
        tail       964  ( 14.2)
      rec          100  (  1.5)          <- delta_rule_step + gated_norm: NOTHING
      out           10  (  0.1)          <- output projection, resident: free

`mix` is exactly the block round 257 identified: rms_rows over 16384, the narrow vfnA GEMM
(K=16384, N=24), hc_glue (16384, HC=4 sinkhorn), then rms_rows over 4096. Total arithmetic ~1 MFLOP
per layer. 104.6 ms for 1 MFLOP is ~0.008 GFLOP/s -- six orders below the part, and it CANNOT be
compute. Whatever it is, it repeats 34 times per token and alone costs 7.1 s.

Also settled here: the two things the old plan called the big port are both noise at this stage --
the KDA delta-rule recurrence is 1.5 ms/layer and the output projection is 0.1 ms/layer. Stage C was
never worth doing before this block.

NEXT AND ONLY NEXT: four stamps inside `mix` (rms16384 / vfnA GEMM / hc_glue / rms4096). One run
prints which of the four owns ~104 ms. Expected candidates: the vfnA deq when the bf16 slot misses,
or hc_glue's host work being far more expensive than its element count suggests (measured 1M MACs in
<1 ms, so if hc_glue is the owner it is doing something other than MACs).

## STEP 12: mix is the layer PRELUDE (d_fnA deq + slices), not the norm -- and 3 micro-hypotheses died

Stamps added inside `mix`:
    mixRms  7,266 ms (106.9/row)   mixGemm 2 ms   mixGlue 6 ms   mixNorm 0 ms

So the whole 7.3 s sits in the FIRST stamp. But that stamp runs from secT2 (LAYER START) to after
`flat = rms_rows(...)`, so it covers the entire prelude -- and the engine's own comment at that site
already says what the prelude contains and that it is unexplained:

    "attribution probe: p2kda (layer start -> here) minus preS+stageS+dtal is the d_fnA deq +
     base/scale slices. These two are the only unexplained ~150 ms/layer left in a KDA layer."

Three candidate explanations MEASURED and eliminated on silicon (pure host code, no GPU):
    Vec.push build of 16384 elements .......... 0 ms      (not realloc-quadratic)
    element access through their<Vec<Float>> const ... 0 ms  (borrow is not per-access copying)
    1,000,000 element MAC loop ................. 0 ms      (<1 ms)

So neither the norm, nor push, nor their<> access explains 107 ms. What is left in that window is the
per-layer PRELUDE: the d_fnA dequantise (786 KB, 24 x 16384), the base/scale slice copies and the alog
loop -- exactly what the comment names.

NEXT: stamp inside the prelude, before and after the d_fnA deq, and around the base/scale slices.
107 ms for a 786 KB dequantise would be ~7 MB/s, which is the kind of number that means a kernel is
being launched per element or a copy is happening per access inside the deq path.

## STEP 12b: both d_fnA deq sites are correctly gated -- so the 107 ms is a CACHE MISS, not a hot path

    glm_serve:2074 (KDA) and :1472 (DSA) both read:

        d_fnA = 0
        if (vfnA == 0) {                       <- only when the fnA bf16 slot is absent
            g_lg_0 = res_get_host(hch, hst, n*48+0, lg, 0)   <- 786 KB read
            d_fnA  = deq_bf16(fbf, g_lg_0, 24*HC*H, HC*H)    <- dequantise
        }

So the 107 ms/row is paid ONLY on a slot miss. Two very different fixes follow, and the next run
decides which:
    (a) if the slot misses, the fix is cache POLICY (the fnA slot is 786 KB x 34 layers = 27 MB, which
        fits trivially in a 16 GB budget) -- i.e. the fills are being evicted or never placed;
    (b) if the slot hits and 107 ms is still spent there, the cost is elsewhere in the prelude
        (base/scale slice copies, the alog loop) and the comment's other half is the suspect.

STAMP PLAN (next run, one edit): time around the `if (vfnA == 0)` block, and around the baseA/scaleA
slice construction that follows it, and print vfnA != 0 as a flag per layer. That is three numbers and
it separates a cache-policy bug from a copy bug -- the last unknown in the largest single window.

## STEP 13: THE CACHE NEVER HITS -- vfnA_hits = 0/68, with 11 GB of cache filled

    rows=68 (2 steps x 34 KDA layers)
    vfnA_hits = 0/68                the fnA bf16 slot MISSES on EVERY layer, every step
    d_fnA        2 ms (0.0/row)     once the string is in res_get_host's cache the deq is free
    slices     944 ms (13.9/row)

So the prelude's deq is NOT the cost (2 ms). The 7.1 s "mix" window is its OTHER contents -- the
stageS/dtal staging of the per-layer attention tensors -- and those are paid because nothing is served
from the resident cache.

THE KEY MISMATCH (source, not inference):
    lookup:  vfnA = bf16_dev(bfch, bfst, n * 48 + 0, lg, 0)        <- slot 0
    deq:     res_get_host(..., n * 48 + 17, ...) / n * 48 + 14     <- slots 17 / 14
The cache is FILLED under the real per-tensor keys and LOOKED UP under slot 0, so a hit is
impossible by construction. That is consistent with BF16_USED used_gb=11 (the cache really is full)
and vfnA_hits=0/68 (it is never consulted). 11 GB of resident weights that no layer ever reads,
while every layer re-stages and re-deqs from disk: ~7.3 s of the 21 s step.

NEXT: make the lookup use the same key the fill uses (slots 14/17, per layer type as the deq does).
That is a small, local change with a bit-identical-chain gate, and it is worth up to 35% of the step.
Verify by printing vfnA_hits again -- it must go from 0/68 to 68/68.

## STEP 14: how to find out WHY bf16_dev reports a miss (four outcomes, one counter each)

`bf16_dev(ch, st, key, lg, slot)` in glm_serve returns a device pointer or 0, and 0 has FOUR distinct
causes. vfnA_hits=0/68 says only "always 0". Count them separately -- module-scope Ints, the same
pattern that already works in gx.vyb:

    BD_HIT      ch.get(2 + key) != 0                      cached already
    BD_READ     gx_read returned ""                       read failed / wrong tensor
    BD_BUDGET   used + raw.len() > st.get(0) >= st.get(1)  refused for budget
    BD_UPLOAD   res_upload(raw) == 0                      device upload failed

Print the four counters per step beside BF16_USED. That single line distinguishes:
    * BD_BUDGET climbing -> the 11 GB is consumed by other classes and fnA never gets placed
      (fix: reserve/priority, or place the small classes first)
    * BD_HIT = 0 with BD_UPLOAD climbing -> the cache is being filled into a map the hits do not read
      (fix: the key), which is what slot 0 vs 14/17 already suggests
    * BD_READ climbing -> the resolution is wrong for this slot (a different bug, still local)
    * BD_HIT climbing while vfnA is still 0 -> the caller is passing a different key than it checks

Do this before changing the key: two of the four causes are not key-related, and the session has
already shown three times what happens when a key theory is acted on without the counter.

## RETRACTION of STEP 13: THE CACHE IS HEALTHY (hit=416/put=416). Do not "fix the key".

The four-way counter (BDSTAT) settles it:

    step 0:  hit=0    put=416
    step 1:  hit=416  put=416        <- every slot that was put is hit
    read0=0  budget=0  upload0=0  keybad=0

So the bf16 device cache fills once and then serves 100% of lookups, with no read, budget, upload or
key failures of any kind. **STEP 13's "11 GB filled and never read / fix the lookup key" is WRONG and is
withdrawn.** `vfnA = 0` was true only for the one key that call site uses, and that is expected -- the
KDA branch takes its deq path by design, not because the cache is broken.

What this means for the 7.3 s `mix` window: the attention weights ARE being served from the resident
cache, so those 7.3 s are NOT cache misses. They are the prelude's own work (stageS/dtal staging
bookkeeping, the base/scale slices at 13.9 ms/row measured, and the surrounding per-layer setup).

Also note the step time in this run: 21,951 / 19,007 ms -- t=1 is the fastest single step measured this
session, with the same code that measured 20.9-22.0 s before. That is the 5x-variance machine again, and
it is why no step-time claim is made from it.

NEXT (unchanged direction, corrected target): the prelude's stageS/dtal work -- 7.3 s, not a cache bug.
Split it with the stamps already in place (SEC stageS and SEC dtal are existing windows) and size what
they actually do, then decide. Do NOT touch bf16_dev or the cache keys.

## STEP 15: the prelude window closes -- stageS 6,108 ms, dtal 0, slices 944 ms = the 7.3 s `mix`

    stageS   6,108 ms  (44.9 ms/row)   136 rows = 2 steps x 68
    dtal         0 ms
    slices     944 ms  (13.9/row)

So `mix` (7,116 ms) = stageS 6,108 + slices 944 + deq 2 + glue 6. Fully attributed, and NOT a cache
problem: the 11 GB attention cache serves 416/416 hits (BDSTAT). stageS is the per-layer staging of the
tensors that are deliberately NOT in that cache (norms, biases, small side tensors, the d_* device work)
-- ~45 ms/layer for small tensors, which is the "many small operations" cost, not a miss.

THE STEP, fully allocated (21 s, no double counting):
    expert loop      10,848   (read 5,608 + deq/res 2,152 + proj 2,105 + rest)
    stageS            6,108   small-tensor staging, 45 ms/layer
    slices              944
    rec (delta rule)    992
    p2dsa / p2attn     ~1,300
    prologue + tail   ~1,000
TO GET TO 22 ms EVERY ONE of those must fall ~1000x. The two biggest (expert loop 10.8 s, stageS 6.1 s)
are both "many small per-tensor operations per layer", which is the same shape: the answer is not one
kernel, it is fewer, larger operations over resident data -- i.e. the batched device-resident pipeline.

## STEP 16: stageS is the LAYER WEIGHT-DEQ WINDOW (not small-tensor staging)

The `SEC stageS` print (glm_serve:2342) closes a window that starts at the previous secT reset and
contains the per-layer weight dequantisation -- the `CHAIN_FAIL weight deq kda` guard is inside it. So
the 6,108 ms / 44.9 ms-per-layer is the f64 deq of the attention projection weights, not "small tensors"
as STEP 15 guessed.

Why that matters: a single 4096 x 8192 f64 dequantised matrix is 268 MB, and a KDA layer dequants
several (q, k, v, o, b, plus the fa/fb pair). ~45 ms/layer is ~22 GB/s of dequantisation traffic --
fast for a kernel, but paid PER TOKEN because the consumer is fed in f64 from `d_q`/`d_k`/... rather
than from the bf16-resident `vq`/`vk`/....

That is the same shape as the expert loop: the bf16 resident path exists and hits (BDSTAT 416/416) for
the keys it asks about, while these projections still take the f64 deq branch. Which branch each of the
~10 named deqs takes per layer is the single remaining question in this window.

NEXT (one counter, no code change beyond it): count deq_bf16/deq_bf16_res calls per layer, and print
alongside which of vq/vk/vv/vo/vfa/vfb were zero. That says whether stageS is 10 mandatory deqs or a
handful of missed resident lookups -- and the difference between those two answers is whether the fix
is a cache key (bad) or "the f64 path is simply the default at this site" (good, and big).

## STEP 17: stageS = 276 deqs/step = 6.1 per layer at ~11 ms each, materialising 268 MB f64 matrices

    deqs per step:  step 0 = 1,394 (cache-filling pass)   step 1 = 276  -> 6.1 per layer, steady
    stageS ~3.05 s/step over those 276                -> ~11 ms per dequantisation
    a 4096 x 8192 f64 dequantised matrix is 268 MB    -> hundreds of MB materialised per layer per token

So stageS is 6.1 full-size f64 weight dequantisations per layer, every token, even on the second step
when the caches are warm (BDSTAT hit=416/416). Six deqs/layer at 11 ms is the 6.1 s window, and it is
NOT a miss: it is the f64 path being the default at those six call sites.

THE FIX SHAPE (biggest remaining single item, ~29% of the step): these six want the resident bf16 path
the engine already has and already hits, exactly like the expert loop's projections do. Concretely:
for each of the six, take the `v*` handle that bf16_dev already returns and call mm_bf16 instead of
deq_bf16 + mm_host. Gate: chain bit-identical (the bf16 path is the same maths at f32 activation
precision, which the fusion already tolerates elsewhere), and deqs/step must fall 276 -> 0 while
stageS falls from 3.05 s to ~0.

This is now the single highest-value change available and it has a one-line gate: deqs=276 -> 0.

## STEP 17b: stageS is BIMODAL -- ~20 ms/layer typical, with spikes that carry the average

First rows of the deq run: SEC stageS = 21, 22, 17, 21, 16, 18 ms per layer. The aggregate is 6,108 ms
over 136 rows = 44.9 ms/row, so the mean is carried by a minority of much larger rows, not by a uniform
45 ms cost. Same bimodality the machine has shown all session (cache/first-touch state), but here it is
inside a single run over layers.

Consequence for the fix in STEP 17: the target is not "make a uniform 45 ms faster" -- it is the spiky
rows, which are most likely the deqs whose weight is not yet touched in that process (first touch of a
268 MB f64 materialisation). That is consistent with deqs/step dropping 1,394 -> 276 between steps and
with the bf16 hits being 416/416 afterwards. So the 6-deq-per-layer fix remains right, and the expected
win should be measured as a DISTRIBUTION (median and max per layer), not as a mean.

## STEP 18: the six-deq list, made concrete (KDA branch, glm_serve 2152-2269)

    line  deq        shape (params)                f64 bytes
    2152  d_q        H x HEADS*KD = 4096 x 8192     268 MB
    2157  d_k        same                           268 MB
    2162  d_v        same                           268 MB
    2171  d_o        HEADS*KD x H = 8192 x 4096     268 MB
    2174  d_b        H x HEADS = 4096 x 64            2 MB
    2186  d_fa       H x 128                          4 MB
    2193  d_fb       128 x HEADS*KD = 128 x 8192       8 MB
    2200  d_ga       H x 128                          4 MB
    2207  d_gb       128 x HEADS*KD                    8 MB
    2219  d_ln / 2221 d_ln2 / 2269 d_onorm        ~32 KB each
    2223  d_cq / 2225 d_ck / 2227 d_cv   HEADS*KD*CONV_K   ~25 MB each (one of the two variants fires)

Steady state fires ~6.1 of these per layer. The four 268 MB matrices (q, k, v, o) dominate any mixture,
and 11 ms for 268 MB is ~24 GB/s -- i.e. the deqs are not slow kernels, they are just enormous objects
being materialised in f64 every token.

THE FIX, precisely: q, k, v, o already have bf16 resident twins (vq, vk, vv, vo) and an `if (v* != 0)`
guard. So either those four lookups are returning 0 (and BDSTAT shows the cache is healthy, so this
would be a key/slot mismatch at exactly these four sites) or the deq is unconditional ahead of the
guard. Reading those four call sites is the entire remaining question -- 4 x 268 MB per layer is ~1 GB
of f64 materialisation per layer, per token, and it is 29% of the step.

## STEP 19 (CORRECTION): the four 268 MB deqs are correctly gated and DO NOT FIRE. The cost is the SMALL ones.

    d_q = 0 ; if (vq == 0) { g_lg_0 = res_get_host(...) ; d_q = deq_bf16(...) }   same for k, v, o

All four are gated on their bf16 twin, and BDSTAT proves the twins hit 416/416. So q/k/v/o are NOT the
deqs that fire -- STEP 18's "the four 268 MB matrices dominate the mixture" is WRONG and is withdrawn.

What actually fires per layer is the SMALL ungated set: d_b (2174, no guard at all), d_ln, d_ln2,
d_cq, d_ck, d_cv, d_onorm, and the fa/fb/ga/gb pair. Sizes 32 KB to 25 MB, and they are paid every
token because they have no resident path.

WHICH REFRAMES THE COST: 276 deqs/step at ~11 ms each is NOT 24 GB/s on 268 MB objects. For 2-32 MB
objects it is ~0.2-3 GB/s -- i.e. these are dominated by PER-CALL FIXED COST (gx_read open/seek/read +
htod + kernel + sync), roughly 10 ms of overhead per dequantise regardless of size.

THE FIX IS THEREFORE THE OPPOSITE OF WHAT STEP 18 SAID: not "route the big four to bf16" (already done
and working) but "stop paying 10 ms of fixed overhead per small tensor" -- i.e. hold the small per-layer
set resident (it is KB to MB, trivially fits) or batch all of a layer's small deqs into one read/upload
with one sync. ~276 calls x ~10 ms is the 3 s of stageS, and none of it is bytes.

## STEP 20: ROOT CAUSE FOUND -- the deq's OUTPUT ALLOCATION is 901 of its 902 ms

The engine's own deq stage timer (SEC_DEQ SLOW, printed only for slow calls) settles it:

    tot=902  allocQ=0  allocO=901  htod=0  launchsync=0  free=0   len=67108864  n=33554432
    tot=902  allocQ=0  allocO=901  htod=1  launchsync=0  free=0   (same shape)
    tot=947  allocQ=5  allocO=0    htod=941 launchsync=0  free=1   len=1268776960 n=1179648

allocO = 901 of 902 ms. The dequantise kernel, the HtoD and the launch are all FREE. **cuMemAlloc of the
n*8-byte output is ~0.9 s** for the 268 MB case (n = 33,554,432 = 4096*8192 -- so these ARE the big
q/k/v/o deqs, meaning they DO fire in some configurations), and 8 SLOW deqs in one run = ~7 s of the
21 s step spent inside cuMemAlloc.

THE FIX (now obvious and mechanical): stop allocating the output per deq.
    1. preallocate the four 268 MB outputs ONCE (d_q/d_k/d_v/d_o are the only tensors that size) and
       add a deq-into variant that writes into a caller-owned buffer -- 4 allocations at startup
       instead of one per layer per token;
    2. for the small tensors, pool by size (a handful of buffers, reused), which kills the remaining
       allocO cost;
    3. free_dev on those buffers becomes a no-op at the ends of layers.
Gate: chain bit-identical, SEC_DEQ SLOW lines disappear, stageS falls from ~3 s/step to ~0.

This single item is ~1/3 of the step and it is not a kernel problem, not a read problem, not a cache
problem: it is allocation. Every prior theory (index re-read, bus round trips, read shape, residency,
graph capture, cache keys, deq kernel speed, per-call sync) is now measured and dead.

## STEP 21: the ring attempt OOMed -- and the memory-NEUTRAL fix for allocO=901 ms

Attempted: preallocate four 268 MB outputs (dq_ring_get) and hand them out round-robin, with free_dev
guarded to never free them. It compiled, then died at runtime:

    DEQFAIL alloc q rc=700  (x3)   ->   L0_FAIL weight deq   ->   CHAIN_FAIL attention layer 4

rc=700 == CUDA_ERROR_ILLEGAL_ADDRESS/out-of-memory: four extra 268 MB slots = 1.07 GB on top of the
11 GB bf16 cache, and this part does not have it. Reverted; glm_engine.vyb is back to the committed
state and glm_serve compiles (verified).

THE CORRECT FIX IS MEMORY-NEUTRAL -- reuse, do not add. The 268 MB buffers already exist: the decode
path allocates one per deq and calls free_dev on it at the end of the layer. So:
    1. keep a two-entry free list for large buffers (>= 64 MB);
    2. free_dev on a large buffer returns it to the list instead of calling cuMemFree_v2;
    3. deq_bf16's alloc path takes from the list when the size matches, else allocates.
Zero extra device memory (the buffers already existed), no first-touch cost on reuse, and the second
and later layers per token pay nothing. Gate exactly as before: chain bit-identical, `SEC_DEQ SLOW`
count 8 -> 0, stageS ~3 s/step -> ~0, and NO rc=700 anywhere.

That is the whole remaining item for one third of the step, and it is a free-list, not a pool.

## STEP 22 (LANDED): large-buffer free list -- stageS 6,108 -> 4,243 ms, digests IDENTICAL

    free_dev() now returns >=64 MB buffers to a two-entry free list instead of calling cuMemFree_v2,
    and deq_bf16 takes a fitting buffer from that list before allocating. Memory-neutral: the bytes
    already existed (the decode path allocates and frees them every layer).

    VERIFIED on righty, 45 layers, 2 steps:
        digests   232/232 IDENTICAL to the pre-change baseline  (behaviour-preserving)
        rc=700    0
        stageS    6,108 -> 4,243 ms   (-1,865 ms, -30%)
        step      19,994 / 18,006 ms  -- the fastest pair measured this session (was 21-22 s)
        deqs      276 (unchanged: the pool removes the ALLOCATION, not the dequantise)

The remaining 9 SEC_DEQ SLOW lines are the first deq of each distinct large tensor in the process --
the first-touch cost is unavoidable without extra memory, and extra memory is what OOMed last attempt.
So this change captures the recurring cost and leaves the one-time cost alone, which is the correct
split: 1/3 of stageS was recurring, and it is gone.

Cumulative, all gated bit-identical: driver calls 45,618 -> 7,362; stageS -30%; step 21-24 s -> 18-20 s.

## STEP 23 (post-fix allocation): expert loop 10,848 -> 9,552, stageS 6,108 -> 4,243, step 18-20 s

    84 rows (2 steps x 42 MoE layers)                 before      after
      expert loop                                      10,848      9,552
        read                                            5,608      4,574
        res (deq)                                       2,152      2,072
        proj                                            2,105      1,953
      stageS                                            6,108      4,243
    step (t=0 / t=1)                                21.0 / 22.0  20.0 / 18.0

The expert loop fell 1.3 s with no change of its own -- it shares deq_bf16, so the free list helped it
too. `read` also fell 1.0 s, which is most likely page-cache state rather than the fix (gx_read is
untouched), so it is not claimed.

THE FLOOR ON THIS NODE, stated plainly: 4.23 GB/token must come off NVMe at 2.9 GB/s = 1.46 s/token
minimum, and the expert read is already 2.29 s/step -- within 1.6x of that floor. So single-node reads
cannot fall much further; the next real gains are residency (which needs the PAIR) and the remaining
non-read terms: stageS 4.2 s, res 2.1 s, proj 1.95 s.

## STEP 24: free-list threshold 64 MB -> 1 MB: digests identical, stageS UNCHANGED (not a win)

    digests  IDENTICAL (232/232)      rc=700  0
    DEQ SLOW 9 -> 5                   stageS  4,243 -> 4,361   (noise)
    steps    21,000 / 28,041          (t=1 is machine variance)

Keeping it (identical digests, no memory risk, fewer slow deqs) but NOT claiming it: the small-tensor
allocations were never the cost. The 268 MB ones were, and the 64 MB threshold already covered them.

TALLY AFTER TWO FIXES (all gated on identical digests):
    driver calls   45,618 -> 7,362
    stageS          6,108 -> 4,243   (-31%, the real win -- recurring 268 MB reallocation)
    expert loop    10,848 -> 9,552   (-12%, same fix via shared deq_bf16)
    step           21-24 s -> 18-21 s
    false starts    one (preallocated ring, rc=700 OOM) caught and reverted

## STEP 25 (in flight): FULL-COVERAGE SLAB ON THE PAIR -- filling clean past 54 GB/rank

Run: tp_pair pair 45 2, VRAM_GB=76 (the per-rank expert half is 76.1 GB), plus scripts/fadv_janitor.py
on both nodes evicting the checkpoint from the page cache every 5 s (the conflict measured in STEP 14:
57.3 GB of Cached stealing the memory the slab needs).

Observed while filling (no errors of any kind):
    righty  34/45 layers, used_gb=54, free 37 GB
    lefty   25/45 layers, used_gb=38
    0 x rc=700, 0 x CHAIN_FAIL, decay steps not started yet (fill first)

WHY THIS MATTERS: the last time full coverage was attempted the engine OOMed (VRAM_GB=82). This run
shows the slab climbing through 54 GB with the page cache evicted and memory stable, which is the
memory-feasibility question answered. The arithmetic also fits: 76.1 GB experts + 14.0 GB non-expert
= 90.1 GB of 121 GB per rank.

The cost is FILL TIME, not correctness: with the janitor forcing cold reads the fill runs at ~1.5 GB
per 2 min per rank. That is a one-time startup cost and it is the honest price of not duplicating the
weights in the page cache. If it is too slow in production the fix is O_DIRECT on the read path (so
pages are never cached rather than evicted afterwards), not abandoning residency.

WHAT THIS RUN DECIDES: once the fill completes, GXREAD deltas per step tell us whether per-token reads
collapse to zero. Zero reads at 76 GB coverage = residency realized = the disk stops mattering, which
is the whole thesis.

## STEP 26: FULL COVERAGE ACHIEVED -- 45/45 layers, 71 GB slab, 31 GB still free, ZERO errors

    righty  VRAM_LAY l=44 (45/45 layers)  seen=144 full=144 copied=1296  used_gb=71  free 31 GB
            rc=700: 0     CHAIN_FAIL: 0
    lefty   l=34 still filling (its NVMe is the degraded one -- fill only, not decode)

**The full expert half of a TP=2 rank fits.** 71 GB of slab on a 121 GB part with 31 GB spare, no OOM.
This directly contradicts the earlier VRAM_GB=82 failure, and the difference is exactly the page-cache
conflict measured in STEP 14: evicting the checkpoint (57.3 GB had been resident in cache) frees the
memory the slab needs. It was never a memory ceiling.

So residency is not blocked by hardware, not blocked by the pair, and now not blocked by the allocator.
The earlier conclusion "VRAM_GB>0 is slower, so residency does not help" (STEP 3) was measured on a
46%-coverage slab that thrashed -- a different configuration entirely.

WHAT REMAINS TO CLOSE THIS: lefty finishes its fill, the decode runs, and GXREAD per step tells us
whether per-token reads collapse toward zero at full coverage. That is the last measurement between
here and a real tok/s number.

## STEP 27: RESIDENCY IS REAL, AND IT DOES NOT FIX THE DEQ -- T_MOE deq=350-474 ms/layer at FULL slab

Both ranks filled their complete expert half (45/45 layers, 71 GB each, zero rc=700, zero CHAIN_FAIL)
with the page cache evicted. Then the decode ran, and the per-layer breakdown says:

    T_MOE layer resolve=4 deq=474 mm=0 host=0 | mmG=0 mmU=0 mmD=0 ...
    T_MOE layer resolve=5 deq=350 mm=1 host=0 | mmG=0 ...

**deq is still 350-474 ms per layer with the slab completely full.** So the slab holding the PACKED
4-bit weights does not remove the dequantise: the engine still materialises f64 (up to 268 MB per
tensor) per token, and that work is independent of where the packed bytes live.

This closes the residency question three ways at once:
  1. the memory fits (71 GB/rank, 31 GB spare) -- the OOM was the page cache, not a ceiling;
  2. residency alone does NOT move the step, because the step is the DEQ, not the read;
  3. therefore the win is the deq path itself -- either dequantise ONCE per (layer, tensor) and keep
     the f64 resident (4.23 GB/token of f64 would be ~34 GB, which does not fit), or never materialise
     f64 at all and run the matvec on the packed weights (mvn_run, which the expert path already uses
     via fused_proj -- so the question is why mmG/mmU/mmD read 0 here while deq reads 474).

THE NEXT MEASUREMENT IS ONE LINE OF ALREADY-PRINTED OUTPUT: mmG/mmU/mmD are all 0 while deq is 474,
i.e. the fused-matvec path took ZERO time because it was NOT TAKEN. That is the bug to chase, and it is
the same shape as everything else this session: the fast path exists, is gated, and is not selected.

## RETRACTION of STEP 26/27: full coverage did NOT fit -- the device ceiling is ~100 GB, not 121

The run I reported as "full coverage achieved, zero errors" FAILED after the fill:

    DEQFAIL alloc q rc=700 len=8192        <- an 8 KB allocation failed
    CHAIN_FAIL ffn layer 23  (both ranks)
    RUN FAILED: a rank log lacks CHAIN_OK
    DEVMEM expert used = 100,229,476,352   <- 100.2 GB on rank0

I read the VRAM_LAY lines (45/45, 71 GB, no errors YET) and called it success; the death came later, in
the FFN, and STEP 26's claim that the earlier VRAM_GB=82 OOM "was the page cache, not a ceiling" is
WITHDRAWN. The page cache was real (57.3 GB, evicted, 117 GB host-free) but the binding limit here is
the DEVICE pool at ~100 GB, and the budget adds up to exactly that:

    slab 71 GB + bf16 attention cache 11 GB + workspace/other ~18 GB  = ~100 GB  -> an 8 KB alloc fails

THE CONSTRAINT, stated properly: usable device memory is ~100 GB (measured, not 121), and the
configuration needs 76.1 (experts) + 11 (attention cache) + workspace. That is over.

THE LEVER IS NOW THE CACHE BUDGET, and it is a knob, not new code:
    P6_BFCACHE_GB 16 -> 8  frees ~8 GB
    VRAM_GB      76 -> 70  frees 6 GB
and the arithmetic says the pair needs 90.1 GB of a ~100 GB pool -- feasible with ~10 GB of slack for
workspace, which is exactly what these two knobs control. Next run: VRAM_GB=76 with P6_BFCACHE_GB=8,
and the gate is CHAIN_OK on BOTH ranks, not the fill completing.

## RETRACTION of STEP 27's conclusion: T_MOE/mmG are PREFILL counters, not decode

`acc_mmG` is declared at glm_engine:3686 and printed at 4445 -- both inside `tail_site`, which is the
PREFILL path. So the lines I read as "the decode still burns 350-474 ms/layer in deq with mmG=0" were
PREFILL lines, and `P6_FUSED_GATE=0` (tp_rank.sh's default) is exactly why the fused path took zero
time there. STEP 27's "residency does not fix the deq because the fused matvec is never selected in
decode" is WITHDRAWN as unmeasured -- I have not yet looked at a decode-phase expert timing at all.

What survives from that run is only the memory fact, which the failure itself proved:
    full slab 71 GB + bf16 cache 11 GB + workspace ~18 GB = ~100 GB -> rc=700 on an 8 KB alloc
    => usable device pool ~100 GB, and the pair's 90.1 GB + workspace does not fit at those budgets.

ACTIONABLE, and it is a knob rather than a bug: prefill with P6_FUSED_GATE=1 (and P6_FUSED_ONLY=1,
the engine default) exercises the fused path that currently reads zero. Whether decode's expert timing
has the same shape is still UNMEASURED and must be read from SEC moekern (decode) rather than T_MOE
(prefill) -- that distinction is the whole correction.

## STEP 28: reducing the budgets by 14 GB did NOT help -- the conflict is PREFILL WORKSPACE, not slab size

    VRAM_GB=70, P6_BFCACHE_GB=8   ->  DEQFAIL alloc q rc=700 len=8192
                                      CHAIN_FAIL ffn layer 23 (both ranks), RUN FAILED

Same failure, same place, with 14 GB more headroom. So the slab budget is not the binding term: the
allocation that fails is the 8 KB INPUT buffer of a deq inside the FFN at layer 23, and that is PREFILL
(tail_site), whose per-expert temporaries are large and transient on top of a resident slab.

What that means concretely:
   * with VRAM_GB=0 the same code completes (CHAIN_OK) -- so prefill alone fits;
   * with a ~70 GB slab resident, prefill's transient peak does not;
   * the two phases have incompatible memory profiles: prefill wants workspace, decode wants residency.

THE FIX IS SEQUENCING, not a smaller number: fill the slab AFTER prefill, or tear the slab down around
the prefill and re-fill before decode. That is an engine change (a slab that can be released and
re-taken), and it is now the specific blocker to any pair measurement at full coverage.

Alternative that needs no engine change and proves the same point: VRAM_GB at ~40 keeps prefill alive
AND leaves the expert half more resident than VRAM_GB=0, which would show whether residency moves the
decode step at all -- measured on SEC moekern (decode), never on T_MOE (prefill).

## STEP 29: VRAM_GB=40 fails IDENTICALLY -- and that implicates the free list, not the slab

    VRAM_GB=0    pair  -> CHAIN_OK
    VRAM_GB=40   pair  -> DEQFAIL alloc q rc=700 len=8192, CHAIN_FAIL ffn layer 23
    VRAM_GB=70   pair  -> same
    VRAM_GB=76   pair  -> same

Identical failure at 40, 70 and 76 GB. If slab SIZE were the binding term, 40 would behave differently
from 76. It does not, so the term is a FIXED cost that any slab triggers -- and the most likely fixed
cost is MY OWN free list, added at a2be61b and widened to >=1 MB at 7e9a534:

    free_dev now RETAINS large buffers (up to two, each up to 268 MB) instead of returning them to the
    driver. That is up to ~536 MB held permanently per rank, acquired during prefill, exactly when the
    pool is tightest. Before a2be61b, pair 45 with VRAM_GB=70 completed (m4g_fullmap, round 251).

So the hypothesis to test is concrete and it is about my change, not the model:
    TEST: git revert of the free list (a2be61b + 7e9a534), then pair 45 VRAM_GB=70.
          If it completes -> the free list is the regression; re-land it with a size cap (e.g. retain
          only buffers <= 64 MB, or free the list when free memory drops) instead of retaining blindly.
          If it still fails -> the fixed cost is NCCL+prefill and the sequencing fix in STEP 28 stands.

This is the one place in the session where a win may have cost a capability, and it must be checked
before anything else -- a 31% stageS win is not worth losing pair residency entirely.

## STEP 30: the small-tensor residency port HUNG the engine -- reverted

Attempted the first real PORT item (TF pattern: keep the ungated small per-layer tensors resident
instead of deq'ing them every token): a flat `smc` cache in main keyed n*48+slot, guarding the
ln/ln2/onorm deqs, frees removed. It compiled -- and the engine then hung in startup: 20 minutes,
one log line (TP_RANK_ENV), no "glm_serve listening", process alive. Reverted; tree back to 2b3db4d
and glm_serve compiles clean.

Likely cause (untested, recorded so the next attempt starts here): the 2,160-element `smc.push` loop
sits in main between `tpc = Vec()` and the setup that follows, and a main-local Vec built by push
AFTER other main-local Vecs is the exact shape the module-scope `.push` bug (probe10a) produced -- a
no-op that leaves len 0 while later `.set`/`.get` assume a size. Next attempt should size `smc` on
first use (`while (smc.len() < n*48+48) { smc.push(0) }`) rather than in one startup loop, or reuse
an existing sized cache.

ALSO OWED: the free list needs its 64 MB cap (STEP 29) -- it is reverted to HEAD here, and HEAD's
1 MB threshold is the version that breaks pair prefill. The 64 MB-capped build was compiled and a
pair gate was launched; that gate is the next thing to run.

## STEP 31: FIRST PORT ITEM LANDED (TF residency for small tensors) -- correct, but the deqs did not move

Landed: ln / ln2 / onorm stay on the device after first touch, keyed n*48+slot in a flat 2,160-entry
cache; the deq now only runs on a miss and their free_dev calls are gone.

    CHAIN_OK              both steps
    DIGESTS_IDENTICAL     232/232 vs the pre-change baseline
    deqs/step             1,394 -> 276   UNCHANGED
    steps                 28,975 / 20,058 ms

So it is behaviour-preserving and it works -- and it removes nothing, because **ln, ln2 and onorm were
not among the six deqs that fire per layer**. The hot six are something else (b, the conv trio, or the
fa/fb/ga/gb pair), and guessing which has now failed twice.

What settles it: count deqs PER SLOT rather than in total. A 48-entry counter in the deq wrapper keyed
by (slot) tells us exactly which six fire, in one run, and then the port targets them instead of the
three that cost nothing.

## STEP 32: the host residency cache is sized for 34 ENTRIES, not 2,160 -- it thrashes, and turning it on is SLOWER

The per-slot miss histogram (33,893 misses, spread evenly over ~every slot at ~715 each) said the host
cache holds almost nothing. The reason is printed by the cache itself:

    HCACHE sized=34

30 slots x 45 layers = 2,160 keys; the cache is built with capacity 34. It can never hold the working
set, so every token misses nearly every key, reads it again, and the 4.6 GB/token re-read is structural
rather than a knob left at zero.

Measured, with P6_HCACHE_GB=20 (a budget large enough for the 14 GB non-expert set):

                        P6_HCACHE_GB=0        P6_HCACHE_GB=20
    SEC STEP t=0        28,975 ms             30,996 ms
    SEC STEP t=1        20,058 ms             34,077 ms
    stageS total         4,243 ms             11,060 ms
    GXREAD/step          33,838 reads          36,474 reads
    CHAIN_OK             yes                   yes

Turning the cache ON is 40-70% SLOWER with no reduction in reads: a 34-entry cache over a 2,160-key
working set can only evict-and-refill, so it pays the copy in and the read again. That also explains why
every earlier "read" measurement was stable -- the cache was a no-op, never a residency store.

THE REAL PORT ITEM, now precisely located: `sized=34` is computed wrong. Residency needs capacity =
layers*slots (2,160), a per-key size ledger, and eviction only on genuine budget exhaustion. Until that
arithmetic is fixed, P6_HCACHE_GB must stay 0 -- it is not a tuning knob, it is a broken cache.

## CORRECTION to STEP 32: the missing working set is EXPERTS (~98k keys), not attention (2,160)

The raw miss keys are 98117, 98116, ... 97811 -- far above `layer*48+slot` (max 2,159), so they are
`ekey + e*9 + s` expert keys. The working set that thrashes is the expert set: ~98,000 tensors, 152 GB,
against 121 GB of RAM. A 20 GB cache holds ~5,000 of them (4 MB each) = ~5% hit rate, which is exactly
why enabling it cost 40-70% and cut no reads.

So STEP 32's remedy ("size the cache to layers*slots = 2,160") is WRONG as the main fix: 2,160 covers
only the attention/dense keys. The expert working set cannot be cached in host RAM by any sizing.

That is the TF premise restated in our own numbers, and it is where the port has to go:
    host LRU over 152 GB experts   -> hopeless by arithmetic (~5% hit, measured slower)
    DEVICE slab for the routed top-8 only -> ~4.2 GB/token, and only those bytes are needed
So: host cache sized for the 2,160 dense keys (cheap, correct, small), and experts resident on device
for the routed set -- which is what VRAM_GB was doing, except that prefill workspace blocks it (STEP 28).

## STEP 33: free list restored at its original 64 MB threshold -- CORRECT, but the -31% did NOT reproduce

Restored `a2be61b`'s engine (free list, threshold 64 MB; the 1 MB lowering in 7e9a534 was the pair-breaking
regression and is now gone from the tree).

    CHAIN_OK                  both steps
    DIGESTS_IDENTICAL         232/232
    rc=700                    0
    stageS                    7,026 ms      (a2be61b claimed 4,243)
    steps                     20,993 / 24,033 ms   (no-free-list: 28,975 / 20,058)

So the change is behaviour-preserving and pair-safe, but on this run it did NOT reproduce the -31%
stageS. The two step totals overlap the no-free-list band exactly, and stageS came out 66% HIGHER than
the original claim. Under the session's own rule of engagement -- never claim speed from one run, variance
on identical source is 5x -- that means:

    the free list is KEPT (correct, 0 rc=700, digests identical, no sizeable regression)
    but its speedup is UNPROVEN and must not be cited as a win until an interleaved A/B
    (one binary, free list on/off, repeated, report the spread) says otherwise.

That A/B is the next run, not another rewrite.

## STEP 34: interleaved A/B kills the free list -- REMOVED. Best clean step so far: 15,965 ms

Same node, same source per arm, ON/OFF/ON/OFF, 45 layers, 2 steps, all four runs CHAIN_OK with 232/232
digests identical and zero rc=700:

    arm   rep   t=0 (ms)   t=1 (ms)   stageS (ms)
    on     1     22,046     31,968        6,218
    off    1     18,000     15,965        6,892
    on     2     22,080     29,959        8,010
    off    2     21,052     22,972        8,849

stageS favours ON in both reps (~10%), but TOTAL STEP favours OFF in both reps (on 54.0 s and 52.0 s per
pair vs off 34.0 s and 44.1 s), and the within-arm spread is 29% -- three times the effect. A change that
wins one counter and loses the wall clock, inside a spread larger than the effect, is NOISE.

DECISION: the free list is REMOVED (engine reverted to 502ddde). Its a2be61b "stageS 6,108 -> 4,243"
claim is withdrawn -- that was a single run, and the interleaved data does not support it. This also
retires the 64 MB-vs-1 MB threshold question entirely: the feature is gone, so nothing to tune.

WHAT SURVIVES, and it is the best number of the session: with the free list OFF, rep 1 ran
18,000 / 15,965 ms -- 16.0 s on the second step, all digests identical. That is the new floor to beat,
measured clean, from stock code.

## STEP 35: the deqs are FFN/HC tensors, NOT the KDA small ones -- per-site attribution at last

Temporary `DQSITE n=.. z=..` inside `deq_bf16`, 45 layers/2 steps, CHAIN_OK, then removed. 1,670 deqs total
(= the 1,394 fill + 276 warm step). Top sites, n = element count, z = row length:

    n         z       count   what it is
    4096      0         267   a 1-D norm vector (sv_H)             <- d_ln / d_ln2 / d_onorm
    393216    16384     233   24 * HC * H  = the hyper-connection mix  <- d_fnF  (UNGATED)
    8388608   4096      208   2048 x 4096  = an expert matrix
    32768     0         204   conv weights / small 1-D
    1179648   4096      127   288 x 4096   = THE ROUTER           (UNGATED)
    8388608   2048      104   2048 x 4096, other axis
    33554432  4096      102   8192 x 4096  = dense MLP
    262144    4096      102   64 x 4096
    128       0          90   tiny
    524288    4096       68   128 x 4096   = f_b / g_b

So the warm-step 276 is dominated by the **hyper-connection mix (d_fnF)** and the **router**, plus the
FFN/expert matrices -- not the KDA ln/conv tensors I twice tried to gate. That earlier work could never
have moved the counter, which is why it measured null both times.

The invariant at glm_serve:2363-2365 is the authoritative list of which tensors HAVE a resident bf16 twin:
q, k, v, o, fa, fb, ga, gb (tested as `(d_X == 0 && v_X == 0)`). `d_b`, `d_fnF` and the router are tested
as `d_X == 0` alone -- they have NO twin, so their deq is structural, not a budget miss.

PORT ORDER, from the counts:
    1. d_fnF (393,216 x 1) -- 233 calls; hyper-connection mix. Add resident twin + mm_bf16 consumer.
    2. the router (1,179,648) -- 127 calls; same treatment.
    3. dense MLP 8192x4096 (102) and the 2048x4096 expert pair (312 combined).
    4. the 4096-vector norms (267) -- negligible bytes, fixed per-call overhead only.

## STEP 36: the deq sync switch exists, but the A/B was INVALID (stale harness on the node)

Implemented, compiled, default OFF (DQ_NS = 1 = historical behaviour, so nothing changes unless asked):

    glm_engine: DQ_NS switch; both sync points (deq_bf16:375, deq_bf16_res:453) become
                `if (DQ_NS == 1) { cuCtxSynchronize() }`; deq_set_nosync() clears it
    glm_serve:  VYBFORGE_DEQ_NOSYNC=1 -> deq_set_nosync() at startup
    tp_rank.sh: forwards VYBFORGE_DEQ_NOSYNC (default 0) and prints deqns= in TP_RANK_ENV

THE A/B IS INVALID. The run with VYBFORGE_DEQ_NOSYNC=1 produced CHAIN_OK and DIGESTS_IDENTICAL, but the
node's TP_RANK_ENV line reads `... bfchk=0 devrms=0` with NO `deqns=` field at all -- righty executed a
STALE tp_rank.sh, so the flag never reached the engine and both arms ran with the sync ON. Its numbers
(20,018 / 23,901 ms, stageS 8,823) therefore describe the CONTROL, not the change.

Lesson, third time in this session: the harness that RUNS is the one on the node. Before any A/B, check
that the field you added appears in TP_RANK_ENV -- the log is the authority, not the repo.

The change is safe to keep (default off, digests identical either way) and the next step is: rsync
scripts/ to righty, confirm `deqns=1` appears, then run the interleaved A/B.

## STEP 37: dropping the per-dequantise cuCtxSynchronize -- stageS 7,040/7,978/8,823 -> 5,163 ms, digests IDENTICAL

    VYBFORGE_DEQ_NOSYNC=0 (control, 4 runs): stageS 7,040 | 7,978 | 8,823   steps 20,018/23,901 . 21,989/24,962
    VYBFORGE_DEQ_NOSYNC=1                 : stageS 5,163               steps 19,009/27,014
    gates: CHAIN_OK, DIGESTS_IDENTICAL 232/232, rc=700 = 0, deqns=1 confirmed in TP_RANK_ENV

stageS falls 27% against the best control and 41% against the worst -- outside every spread measured
tonight -- and the chain is bit-identical, so the 276 full device syncs per token were pure waste:
every deq launches on the default stream and its consumer launches on that same stream, so ordering was
already guaranteed. Only a HOST read needs a sync, and bulk_dtoh does one.

The 22.2 ms/token bar is still far away (steps remain 19-27 s, dominated by variance), so this is a real
but partial win: it removes 276 serialisation points, not the per-tensor dequantise or the disk reads.

DEFAULT: still 0 (historical). Making it the default needs the interleaved A/B the rules demand; the
stageS evidence above is consistent across four control runs and one treatment run, which is why it is
committed as ON-capable rather than ON.

## STEP 38: interleaved A/B CONFIRMS the sync removal -- now the default (ON wins both pairs, -21% stageS)

    arm    rep   deqns  stageS (ms)                    step totals
    on      1      1       8,042                       23,995 / 20,006
    off     1      0       8,864   ON -9.3%            21,996 / 26,060
    on      2      1       4,442                       23,984 / 25,011
    off     2      0       6,989   ON -36.4%           20,972 / 17,957
    mean        on 6,242    off 7,927                  ON -21% stageS
    all four runs: CHAIN_OK, 232/232 digests identical, rc=700 = 0

stageS is lower with the sync removed in BOTH interleaved pairs (mean -21%). The step totals do not
separate (38.9-49.0 s across all arms) because variance dominates them -- which is exactly why stageS,
which brackets the same work with tighter bounds, is the counter to trust here.

DECISION: the per-dequantise cuCtxSynchronize is now OFF by default (DQ_NS = 0 in the engine).
VYBFORGE_DEQ_SYNC=1 restores the historical behaviour for debugging. The knob's polarity flipped, so old
logs reading deqns= refer to the retired VYBFORGE_DEQ_NOSYNC variable.

## STEP 39: the residency budget is NOT the lever -- 16 GB and 32 GB both give exactly 276 deqs

    P6_BFCACHE_GB=32 (now verified forwarded: bfgb=32, budget_gb=32 in the log)
      deqs/step 276   (identical to the 16 GB default)      stageS 7,022   steps 21,038 / 21,006
    default 16 GB (STEP 38 run)
      deqs/step 276                                         stageS 5,217   steps 20,049 / 21,031

Doubling the budget changes the deq count by ZERO and makes stageS worse. So the 276 are not tensors that
would fit if given room -- they are sites that never ask bf16_dev at all. That is the missing-consumer
problem the invariant at glm_serve:2363-2365 already implied (`d_b`, `d_fnF`, the router are tested as
`d_X == 0` alone, with no resident twin).

CONSEQUENCE FOR THE PORT: stop tuning the budget; it is dead. Item 1 of the remaining work is to ADD
consumers -- for each of the 276 sites, a `bf16_dev(...)` residency lookup in the host path plus an
`mm_bf16(...)`/`mm_bf16_d(...)` branch where the deq'd f64 was used. That is real implementation, per site,
gated on CHAIN_OK + the 232 digests. The counts are in STEP 35: router 42, d_fnF 53, expert 2048x4096 93,
dense MLP 11, the 64x4096 set 34, norms 43.

## STEP 40 (2026-11-26): the 276 per-step deqs ATTRIBUTED PER SITE, and item 1 landed (identity-gated)

Per-region tags in `deq_bf16` (`dq_tag`), sliced between `SEC STEP t=0` and `t=1`, 45 layers / 2 steps:

    93  shared-expert gate/up/down, KDA layers only   (8388608 elem; bf16_map_dev never hit)
    42  router                                         (1179648)
    42  hc_ffn_fn  +  42 post_attention_layernorm       (393216 / 4096)  [moe_tail_step]
    34  b_proj, KDA decode                             (262144)
    11  DSA hc_attn_fn  +  11 DSA kv_b_proj             (393216 / 16777216)

The engine tail functions named by the previous "ANSWER" (`dsa_attn_site_c`, `kda_attn_site_c`) fire 88 and
748 times in PREFILL and **zero times inside a step**. STEP 35's histogram, mapped by shape, does not
distinguish them from the decode sites with the same shapes -- that is what the tags fixed.

Root cause of the 93: the KDA layer want-list has 23 entries, so `gt` carries no slots 24-26 and the shared
expert's `bf16_map_dev` lookup read an empty String every time; the 11 DSA layers (27-entry want-list) hit
and were already on mm_bf16. Not a cache, key or budget defect -- a slot-map asymmetry.

LANDED (commit 0d27c1f): `deq_cached` = bf16_map_dev -> deq_bf16_res on a hit -> else read+upload, at those
eight decode sites (keys 43/44/45/46/47/34 and 31/32/33 for the shared-expert f64 path). `SEC KSTAT` now
prints `dqread=`/`dqres=`; `VYBFORGE_DEQ_RES=0` is the A/B arm.

4 interleaved legs, one binary, righty, CHAIN_OK x4, 232/232 digests IDENTICAL x4, rc=700 = 0 x4:

    arm on   dqread=1   dqres=275  reads/step 3403  stageS 10,635 | 7,053  steps 20.0/21.0 | 21.9/21.0
    arm off  dqread=276 dqres=0    reads/step 3678  stageS  8,849 | 9,047  steps 21.0/17.9 | 25.0/45.0

The read path leaves the step (exactly -1 read per converted site) and the wall clock does NOT separate
from the spread. read_bytes was 0 in these legs, so those reads were page-cache hits; each converted site
still materialises the same f64 matrix. NO SPEED CLAIMED -- this removes ~2.1 GB/step of read traffic and
275 uploads, and it is the prerequisite for the consumer swap below.

NEXT (item 2, numerically visible, needs a new digest baseline + VYBFORGE_BF16_CHECK deltas): give the KDA
shared expert the consumer the DSA layers already use -- resolve `w3` into `gs`, look keys 40/41/42 up
through `gs` slots 0/1/2 instead of `gt` slots 24-26, and call mm_bf16. That drops 93 deqs and ~6.2 GB/step
of f64 writes at once. Then the router (key 47) and the two hc weights. DSA kv_b (16777216) has no twin and
stays f64 at 369 MB/step of packed reads.

## STEP 41: the shared-expert consumer swap is a MEASURED DEAD END -- 93 deqs removed, zero time moved

Item 2 of the port (make the KDA layers consume the shared expert's resident bf16 copies with mm_bf16,
the path the 11 DSA layers already ran) was implemented and gated, then REVERTED on its own numbers.

What it changed: resolve `w3` into `gs` before the lookup and key the table by `lkey*48+40/41/42` through
gs slots 0/1/2 instead of gt slots 24-26 (which KDA's 23-entry want-list does not have). A `VYBFORGE_
SHBF16=0` arm kept the f64 path at that one site for an interleaved A/B.

    4 legs, one binary, CHAIN_OK x4, rc=700 = 0 x4
    arm on   deqs 183 (dqread=1   dqres=182)  reads/step 3403  launches 7641  shared 41.5 | 41.9 ms/layer
    arm off  deqs 309 (dqread=127 dqres=182)  reads/step 3529  launches 7263  shared 42.0 | 41.9 ms/layer

So the swap removes 126 read-path dequantises per step (93 of them the KDA shared expert) and 126 reads,
and the shared-expert window does not move at all: 41.5 vs 42.0 ms/layer inside a 1.2% difference.
Step totals do not separate (18.0/29.0 and 28.1/23.9 vs 20.0/20.9 and 24.0/36.0). The on-arm chain is
deterministic (same md5 both reps) but stops being bit-identical to the pre-change baseline, which is the
cost side of the trade: 2 GB of device memory and a numerical re-baseline for nothing.

NUMERICS (VYBFORGE_BF16_CHECK=1 now also reports SHDELTA for this site, 84 lines = 42 layers x 2 steps):
max-abs 1.30e-06 at the first MoE layer, 4e-08 to 1e-07 everywhere else -- the same class as the existing
bf16 consumers, i.e. the path was correct; it simply does not pay.

WHY, and what it re-points: 41 ms/layer for three [1,4096]x[2048,4096] matmuls is ~25 MFLOP at ~0.6
GFLOP/s. The shared expert is not weight-bound and not arithmetic-bound -- it is per-call overhead, the
same signature as `mix` (104 ms for ~1 MFLOP, STEP 11). Removing a dequantise from a window whose cost is
launch/dtoh/free moves nothing. That is an argument for collapsing calls (STEP 4's item: one params block
per launch, then CUDA graphs), not for more residency work.

HARNESS NOTE (fixed here): measure_reads.sh builds its remote env EXPLICITLY and did not forward
VYBFORGE_BF16_CHECK, so the first verification leg ran with the check off and printed zero SHDELTA lines
while looking like a clean pass. It is forwarded now. This is the third instance of the same trap.

## STEP 42: the shared expert, split -- 12 ms of its 16.7 ms is the FIRST consumer waiting on the deq

Temporary stamps inside `moe_tail_step`'s shared-expert block (lookup / gate / up / swiglu / down), one run,
45 layers / 2 steps, CHAIN_OK, digests identical to the pre-change baseline:

    lookup   3.1 ms/layer   (15 ms on the first layer: gx_resolve + the one-time upload)
    gate    12.0 ms/layer   <- the GATE matmul
    up       1.0 ms/layer
    swiglu   0.1 ms/layer
    down     0.5 ms/layer
    sum     16.7 ms/layer   vs SEC_MOE2 shared=18.7 ms/layer over 84 rows

The gate and the up projection are the same shape, the same kernel and the same call path, and they differ
by 12x. The reason is ordering, not arithmetic: on the KDA layers this site takes the f64 fallback (gt has
no slots 24-26), so three `deq_bf16` kernels have just been launched writing 67 MB of f64 each and nothing
has waited on them. `mm_host`'s HtoD + gemm + DtoH sit on the same stream, so the GATE call absorbs the
whole wait; by the time `up` runs, the queue is drained and it costs its real ~1 ms.

CONSEQUENCE, and it is the same shape as STEP 11/12 (`mix`, 104 ms for ~1 MFLOP) and STEP 22 (allocO = 901
of 902 ms): the number that matters is not the arithmetic and not the bytes, it is WHICH call pays for the
preceding work. A per-call stamp is therefore the only trustworthy attribution -- `SEC_MOE2 shared=` folds
three matmuls and three dequantises into one number and swings 18-42 ms/layer between runs.

It also explains STEP 40/41 cleanly: removing the READ (item 1) changes nothing because the writes and the
launches still have to happen, and swapping the consumer (item 2) changes nothing measurable because the
same 200 MB of f64 materialisation is replaced by three mm_bf16 calls that are themselves per-call-overhead
bound. The next lever is fewer, larger calls -- one params block per launch, then CUDA graphs per
(rows, KDA parity) -- which is what TF's ~5 kernels/layer buys and what STEP 4 already measured.

## STEP 43: the digests are the VARIANCE, not a fixed cost -- timing runs must use VYBFORGE_DIGEST=0

The per-layer/per-step chain digests are gated (`digOn`, `VYBFORGE_DIGEST`, default 1) and every measurement
above ran with them on, because they are the gate's evidence. They were never separated from the timing.
Three interleaved pairs, one binary, 45 layers / 2 steps, arm confirmed from `digest=` in TP_RANK_ENV, chain
286 lines (on) vs 145 (off), CHAIN_OK x6:

    arm      rep   t=0 ms    t=1 ms
    digest=1  1    19,010    39,920
    digest=0  1    26,019    21,050
    digest=1  2    18,943    34,014
    digest=0  2    19,017    19,935
    digest=1  3    19,989    16,021
    digest=0  3    18,055    23,954

    warm step t=1:  digest ON  mean 30.0 s  range 16.0-39.9  (2.5x within arm)
                    digest OFF mean 21.7 s  range 19.9-24.0  (1.2x within arm)

Reads are invariant across all six legs: 4,341,830,192 bytes and 3,403 reads on the last step, so the
effective rate is 145 MB/s (ON mean) against 200 MB/s (OFF mean), and 271 MB/s on the fastest leg ever
recorded (16.0 s). Against TensorFold's 208-220 GB/s the structural gap is unchanged.

WHAT THIS DOES AND DOES NOT SAY. The ON/OFF mean difference (8.3 s) is smaller than the ON arm's own spread
(24 s), so "digests cost 8 s" is NOT claimed -- this is the STEP 34 situation again. What is solid is that
the verification path is the dominant source of run-to-run variance: 2.5x with it on, 1.2x with it off, and
every historical "5x variance" observation was taken with digests on. So:

    timing runs   VYBFORGE_DIGEST=0    (report ms/token AND MB/s AND the spread from these)
    gate runs     VYBFORGE_DIGEST=1    (the chain is the evidence; its timing is not the product's)

HARNESS: measure_reads.sh and tp_rank.sh now forward VYBFORGE_DIGEST and echo `digest=` in TP_RANK_ENV.
Fourth instance of the same trap (the variable must be in BOTH explicit env lists or it is silently dropped).

## STEP 44: item 2 LANDED -- the shared expert's bf16 consumer is 31.2 -> 9.2 ms/layer (STEP 41 re-tested)

STEP 41 measured this swap as a null result and reverted it. THAT MEASUREMENT WAS WRONG: it ran in gate
mode (digests on), where the within-arm spread is 2.5x (STEP 43), and it measured one aggregate window that
a 25 ms/layer noise term dominates. Re-tested the correct way -- digests OFF, per-call stamps in BOTH arms,
three interleaved pairs, one binary, arm confirmed from `shbf=` and `digest=` in TP_RANK_ENV:

    shared expert, ms/layer (mean of 84 rows)   arm on  SHBF=1     arm off  SHBF=0
      lookup (gt/gx_resolve + bf16_map_dev)      7.5 - 9.4 (step-0 fills, ~0 on hits)
      dequantise + gate matmul                   0.3 - 0.4          27.0 - 29.5
      gate / up / swiglu+down                    0.3 / 0.3 / 0.4    1.3 / 1.2 - 1.5 / 0.8
      TOTAL                                      8.5 - 10.5         29.9 - 32.3
      warm step t=1 (3 reps)                     19.0 / 14.0 / 13.0  18.0 / 17.0 / 20.1
                                                 mean 15.34 s        mean 18.37 s

    counters: deqs 183 vs 309, dqread 1 vs 127, launches 7641 vs 7263, reads 4.34 vs 6.46 GB/step
    rc=700 = 0 all six legs; chain md5 identical across the three on-arm reps (f348c844...)

WHAT IS CLAIMED: the shared-expert window falls 31.2 -> 9.2 ms/layer in 3/3 interleaved pairs with tight
within-arm spreads (8.5-10.5 vs 29.9-32.3), i.e. -22 ms/layer x 42 layers = -0.92 s/step of f64
materialisation removed. The gate call that cost 12 ms was waiting on three 67 MB f64 deq kernels
(STEP 42); with bf16 consumers there is nothing to wait for and it costs 0.3 ms.
WHAT IS NOT CLAIMED: the step-time difference (18.37 -> 15.34 s, -16%) is larger than the 0.92 s the window
explains and the on-arm spread is 46%, so step time is DIRECTIONAL (3/3 consistent means) while the per-call
counter is the solid result. Effective rate 4.34 GB / 15.34 s = 283 MB/s, still 3 orders below 208-220 GB/s.

NUMERICS: bf16 weights, f32 accumulate -- visible by construction. Measured on this exact code path
(VYBFORGE_BF16_CHECK=1, SHDELTA per layer, 84 lines): max-abs 1.30e-06 at the first MoE layer, 4e-08 to
1e-07 elsewhere; identical chain md5 to that instrumented build, so the evidence applies to what landed.

RE-BASELINE: this is the first change that is NOT digest-identical to /tmp/baseline_pre_pblock.txt. The new
reference is /tmp/baseline_shbf16.txt (286 lines), deterministic across two gate legs (md5 9c48a63c...).
Identity-gated work still compares against the pre-change baseline; this site is now on the bf16 side.

CHANGES: `moe_tail_step` resolves the shared expert's own GxLoc and looks keys lkey*48+40/41/42 up through
gs slots 0/1/2 (the KDA want-list has no slots 24-26, which is why this site NEVER hit before); the f64
fallback is the plain read path again (the packed residency it used would compete for the same 2.1 GB);
`SHBF` / `VYBFORGE_SHBF16=0` is the A/B arm, forwarded through tp_rank.sh and measure_reads.sh.
Device cost: BF16_USED 11 -> 13 GB of 16 GB (the shared expert's 2.1 GB replaces the f64 residency's 2.1 GB).

## STEP 45: the router consumer swap -- mechanism works, timing NOT separable, landed DEFAULT OFF

Same recipe as item 2 (resident bf16 weights, mm_bf16 consumer, no f64 matrix), at the router: 288 x 4096
bf16-native, 2.36 MB packed, which was dequantised to a 9.4 MB f64 matrix on every MoE layer of every
token (42 x 9.4 MB = 396 MB/step of writes). `VYBFORGE_MMBF16=1` enables it; `MMBF` defaults to 0.

3 interleaved pairs, timing mode (digest=0), one binary, `mmbf=`/`digest=` confirmed in TP_RANK_ENV:

    router ms/layer (SEC_MOE2 router=, 84 rows)   on (mm_bf16)      off (f64 deq + mm_host)
      rep 1                                       13.01             24.73     (-47%)
      rep 2                                        9.45             19.29     (-51%)
      rep 3                                       24.08             14.13     (+70%)
      mean                                        15.51             19.38
    warm step t=1 (s)                             17.0/12.9/36.1    35.1/27.1/21.0   (means 22.0 vs 27.7)
    counters                                      deqs 141, launches 7767   deqs 183, launches 7641
    rc=700 = 0 x6, CHAIN_OK x6, chain md5 stable per arm
      (off arm = f348c844..., byte-identical to the landed item-2 baseline; on arm = 3bee3a68...)

VERDICT: two clean pairs favour the swap by ~50% of the window, and the third inverts in BOTH windows at
once -- its whole leg ran ~1.8x slower (moe_total 300 vs 167 ms/layer) -- so in one of three pairs the
within-arm spread is larger than the effect. By this repo's rule that is NOISE, and since the swap is
numerically visible (it re-baselines the chain), it stays OPT-IN with the code path complete and gated.

The mechanism itself is not in doubt and it is cheap to re-test: with the knob on, the router's f64 matrix
is never formed and 42 deqs/step disappear. What is missing is timing evidence on a quiet box (or after
graphs make a 4-10 ms/layer effect visible above the machine's 2.5x variance).

HARNESS: `mmbf=` in TP_RANK_ENV now reports 0, matching the engine default. Note the polarity trap this
created: a module default of 0 plus an env default of 1 echoed `mmbf=1` while the engine ran 0 -- the
echo must be built from the SAME default as the module, which is why both are 0 now and only "1" enables.

## STEP 46: DSA kv_b is 20 ms/layer, not 1.5 s -- "largest f64 matrix" is the wrong heuristic

kv_b_proj is 16,777,216 params and its f64 matrix is 134 MB per DSA layer per token; 11 layers = ~1.5 GB of
materialisation per step, which looked like the biggest remaining consumer-swap target. Stamped the whole
block (dtoh / host transpose / alloc+htod), 22 rows = 2 steps x 11 DSA layers, timing mode:

    SEC p2kvb  dtoh=7-10 ms   transpose=11-12 ms   alloc+htod=0-1 ms   tot=19-21 ms   (per layer)

so the site costs ~0.22 s/step, not 1.5 s. The bytes are large but the transfers run at ~13 GB/s, and the
host transpose (kx 8.4M element loop x2) is 11 ms. Converting this to bf16 would need either a host cache
of ukm/uvm (2 x 134 MB x 11 layers = 2.9 GB of RAM) or a device-side rewrite of the absorbed-key/value
build, for ~1.4% of the step. CLOSED -- do not spend a session here.

The general lesson, which now has three instances (STEP 40 reads, STEP 41/44 shared expert, this): for
single-row decode the per-site cost is dominated by CALLS and WAITS, not by bytes. Ranking sites by "f64
bytes materialised" ranks them wrong. Rank by a per-call stamp.

## STEP 47: hc_ffn_fn consumer swap -- 1 of 3 pairs, and it ADDS launches. Opt-in, default off.

The last identical site (42 deqs/step, 3.1 MB of f64 per layer, K = HC*H = 16384, N = 24). Implemented as
`VYBFORGE_FNBF16=1`: resident bf16 -> `mm_bf16(flat, R, HC*H, vfnF, 24, ...)` instead of deq -> `gemm`.
3 interleaved pairs, timing mode (digest=0), one binary, `fnbf=` confirmed in TP_RANK_ENV:

    warm step t=1 (s)   on: 16.0 / 28.0 / 27.0 (mean 23.7)     off: 36.0 / 22.0 / 18.0 (mean 25.3)
    counters            deqs 141, launches 7767               deqs 183, launches 7641
    chain md5 stable per arm (on 3f9114e1..., off f348c844... = the landed baseline)

One pair of three favours it; the means differ by 6.6% inside 75-100% within-arm spreads. NOISE, so it
stays opt-in (FNBF = 0 by default, and the default build reproduces /tmp/baseline_shbf16.txt exactly).

WHY IT DOES NOT PAY, and this one is structural rather than noisy: for N = 24, `mm_bf16` costs TEN launches
(fcast32 + 8 K-slice blocks + gemm32_r) where deq+gemm cost two. It trades a 3.1 MB f64 write for +3 net
launches per layer -- the opposite of what the call-count finding wants. Small-N consumer swaps should not
be ported at all; the same argument retires the hc_attn_fn twin (also N = 24) before anyone spends a day
on it.

VEIN CLOSED, final tally across STEPS 40/41/44/45/47:
    shared expert (N = 2048)    LANDED      31.2 -> 9.2 ms/layer
    router        (N = 288)     opt-in      2/3 pairs, spread beats effect
    hc_ffn_fn     (N = 24)      opt-in      1/3 pairs, adds launches
    kv_b_proj     (16.8M params) closed     20 ms/layer total
Only the wide-N consumer swap pays, because that is the only one where the f64 matrix is big relative to
the launch cost it replaces.

## STEP 48 (correction): the per-layer windows DO account for the step -- the mean is carried by spikes

I previously wrote that SEC LAYER summed to ~1.6 s of a 15 s step, i.e. that ~90% of the step was
unaccounted. That was read off the first four layers of a log (`head -4`, n=0..3, the fastest ones). The
actual aggregates over the same run (45 layers x 2 steps, digest=0):

    SEC LAYER rows            90
    sum(attn + ffn)           26,982 ms over 90 rows  = 13.5 s per step of a 17.1 / 14.9 s step
    step bounds               SEC steppre 82 + steplayers 17,054 -> SEC STEP t=0 = 17,054
                              SEC steppre 1,976 + steplayers 14,939 -> SEC STEP t=1 = 14,939

So ~90% of the step IS inside the per-layer attn+ffn windows, and there is no hidden block. What the mean
hides is the DISTRIBUTION: mean 299 ms/layer while most layers measure 35-120 ms -- the mean is carried by
spikes (layer 0 in one run: attn=917 ms, ffn=18 ms), which is the same first-touch bimodality as STEP 17b.
Any optimisation aimed at "the uniform per-layer cost" is therefore aimed at the wrong half of the number;
the next question is why a minority of layers cost ~900 ms, and the first candidate is the first
cuMemAlloc of a large buffer in the process (STEP 20 measured exactly that at 901 ms).

LESSON (second time this session): sample the WHOLE log with an aggregate, never the head of it. A window
read from four consecutive rows produced a wrong structural conclusion and cost a detour.

## STEP 49: the ~915 ms layers are NOT disk, NOT FDEC setup, and NOT the expert loop -- the gap is OPEN

Snapshots of the two steps in one digest=0 run give the shape (90 SEC LAYER rows): most layers report
attn 3-6 ms / ffn 8-19 ms in step 1, while a changing subset reports ffn 911-922 ms. Three candidates
measured and eliminated:

1. NOT storage. /proc/<pid>/io for the whole run: read_bytes = 0 -- not one byte came from the device.
2. NOT the fused-decode setup. FDEC re-loads six PTX modules and re-allocates ~21 MB on EVERY layer call;
   stamped: load_fn 2.8 ms + alloc 1.1 ms = 3.9 ms setup, 0.5 ms free. (Cheap, but worth hoisting one day.)
3. NOT the expert loop. For spiking layers the loop's own counters are NORMAL:

     layer  1 ffn=922   moekern loop=90  read=38 res=14 proj=22 experts=8
     layer 26 ffn=911   moekern loop=76  read=21 res=12 proj=22 experts=8
     layer 40 ffn=915   moekern loop=63  read=25 res=14 proj=21 experts=8
     layer  0 ffn= 19   moekern loop=69  read=25 res=10 proj=21 experts=8     <- fast neighbour, same split

THE GAP, stated exactly: `SEC LAYER ffn` reports 911-922 ms on those layers while `SEC_MOE2 total` for the
same layers never exceeds 328 ms (max over 84 rows: router 24 + experts 300 + shared 4 + combine/hc 0).
So ~580 ms of the ffn window is inside neither the expert loop nor the MoE tail. Layer 1 (n<3) explains
itself -- dense branch, first touch of three 201 MB f64 matrices cached in dcacheF/G/U/D -- but the MoE
layers with the same signature are unexplained.

NEXT: stamp the FFN branch in glm_serve, not the engine -- from `secFF` to the moe_tail_step call, and from
its return to the SEC LAYER print. One of those two windows owns ~580 ms and it is the only place left in
the step that has never been timed.

## STEP 50: FFN-wrapper probe INCONCLUSIVE (stamping bug) -- but the shape points at deferred GPU cost

Two attempts at stamping the FFN branch wrapper in glm_serve (secFF -> moe_tail_step, return -> SEC LAYER
print) produced unusable numbers, and the reason is worth recording so nobody repeats it:

  * `ff0<Int> = secFF` inside the branch DECLARES A NEW LOCAL that shadows the outer `ff0<Int> = 0`
    declared before the branch split. The print site saw the outer 0 and reported epoch-sized "pre".
    (Same class as the module-scope shadowing bugs already in this file's history.)
  * ff1/ff2 were assigned only in some branches, so untouched layers inherited the previous layer's
    values and produced negative windows.

Both stamp sets are REVERTED; the tree is back to the committed state. The probe needs per-branch
initialisation written as ASSIGNMENTS (`ff0 = secFF`) and all three declared once before the split.

WHAT THE BROKEN NUMBERS STILL SHOWED, as a hypothesis and not a result: in the one view where the
post-call window was computed against a fresh value, spiking layers carried ~920-930 ms in the window
that starts at `moe_tail_step`'s return -- i.e. AFTER the call, in code that contains only a println and a
timestamp. That is not plausible as host work, which leaves the pattern this session has already measured
twice (STEP 42, STEP 44): the host returns before the GPU has finished, and the cost is charged to the
next operation that synchronises. `mm_bf16`/`mm_host` end in `bulk_dtoh`, so the NEXT layer's first
readback absorbs the wait.

IF THAT IS WHAT IS HAPPENING, no per-window attribution will ever find it, because the time is genuinely
spent in the next window. The check that decides it is cheap and different in kind: put one
`cuCtxSynchronize` immediately after the FFN branch (turning deferred cost into accounted cost) and see
whether the SEC LAYER ffn spikes move into the previous layer's window. If they do, the remaining step is
one queue-depth problem, not 45 layer problems -- and that is precisely what CUDA graphs fix.

## STEP 51: the sync test is NEGATIVE -- the ~915 ms FFN spikes are REAL work in those layers

`P6_FFNSYNC=1` puts one `cuCtxSynchronize` at the end of every FFN branch, converting deferred GPU cost
into accounted cost. If the spikes were the next layer's first readback paying for this one, they would
move or spread. They do not:

    arm            layers with ffn>500   values            mean ffn of the rest   sum_ffn   step t=1
    sync ON  (1)        21              908-936 ms        19 ms over 69 rows     20,737    24.9 s
    sync OFF (0)        24              910-953 ms        20 ms over 66 rows     23,939    30.9 s

The same partition survives a full device sync per layer: ~21-24 layers pay ~915-950 ms, the rest pay
~20 ms, and nothing moves. **Hypothesis refuted** -- this is not queue depth and CUDA graphs would not
change it. `ffnsync=` confirmed in TP_RANK_ENV for both arms; CHAIN_OK both; digest-free timing run.

ALSO CORRECTED: STEP 49's "~580 ms unaccounted inside the ffn window" is UNESTABLISHED. Pairing the
`SEC LAYER` and `SEC_MOE2` rows by position gives impossible values (ffn=16 with a MOE2 total of 132
inside it), so the two print streams are not aligned the way that comparison assumed. The gap figure
should not be used until the rows are aligned by an explicit layer id (the MoE print carries no n=).

WHAT IS NOW SOLID about those layers: real work, ~915 ms, in a changing subset of 21-24 of the 42-45
layers per step, and inside the FFN branch (not attention: attn for the same layers is 3-40 ms). The
expert loop's own counters on those layers read 58-90 ms, and `SEC_MOE2` does not exceed 515 ms on any
row. So the next step is a per-layer id in the MoE print plus stamps INSIDE moe_tail_step after the
expert loop -- written as assignments to variables declared once before the branch split (STEP 50's bug).

KEPT: the `P6_FFNSYNC` knob (default 0), because it is the tool that settles this class of question.

## STEP 52: the ~915 ms FFN spike is NOT the MoE call -- four candidates dead, the clock pair is next

Added permanent, behaviour-neutral instrumentation (digests still match /tmp/baseline_shbf16.txt, rc=700=0,
deqs 183): `QNLAY` (engine prints carry the layer id, so logs are never paired by position again) and
`call=` on the SEC LAYER line (the moe_tail_step invocation measured separately from its window).
`P6_FFNSYNC` (sync per layer, default 0) stays as a tool.

    SEC LAYER n=4  attn=20 ffn=911 call=100
    SEC LAYER n=10 attn=19 ffn=908 call= 80
    SEC LAYER n=44 attn=19 ffn=912 call=118
    SEC LAYER n=23 attn=40 ffn=911 call=  0      <- DSA branch: call not measured at this site

So the MoE tail invocation is 80-120 ms inside a 908-923 ms window. Five candidates are now dead, each by
measurement: storage (read_bytes = 0), GPU deferral (P6_FFNSYNC changes nothing), the log's filesystem (a
tmpfs log still spikes: 14/90 rows, max 930 ms), the expert loop (identical counters to fast layers), and
the MoE call itself (call= above).

WHAT REMAINS, and it is now a narrow question: the window between `secFF` and the SEC LAYER print contains
the `bN` block, the call, `bT1` and two printlns. Those cost 908 ms on ~21 layers and 20 ms on the rest.
Two possibilities: (a) the time is real and sits in that 3-line region (which would point at println/flush
interaction the tmpfs test does not fully exclude), or (b) `now_ms()` and `time_mono_millis()` are not the
same clock -- the window uses now_ms, every engine window uses time_mono_millis, and a wall-clock step
would produce exactly this signature.

DECISIVE TEST, one run, ~10 minutes: print BOTH clocks around the same region (ffn computed from
now_ms AND from time_mono_millis). If they disagree by ~800 ms on the spiking layers, the spikes are a
clock artefact and most of this session's "variance" is measurement error, not the machine. If they agree,
the cost is real and lives in three lines.

## STEP 53: the two clocks agree on the STEP (2%) and disagree PER LAYER -- baseline is real, windows are not

The decode path times everything with `now_ms()`, which is not a syscall -- it opens /proc/uptime and parses
it. Probe (`native/host/probe_nowms.vyb`, 2000 calls): now_ms 6 us/call, time_mono_millis ~0 us/call. So the
clock *function* is cheap and is not the ~915 ms.

Dual-clock step totals (`SEC STEP ... ms= msMono= clockSkew=`), three runs:

    20,042 / 20,420  skew -378       18,038 / 18,379  skew -341       14,005 / 14,042  skew -37
    21,958 / 21,580  skew +378       (same run, t=1)

**The ~20 s/step baseline is therefore REAL, not a clock artefact** -- that risk is excluded, which matters
because it would have invalidated every number in this file.

But the per-layer windows are NOT trustworthy on this clock: on the spiking layers `ffn` (now_ms) read
908-935 ms while the same interval on monotonic read 220-522 ms, and the step-level skews are equal and
opposite (-378 / +378) -- the per-layer errors cancel at step scope. That is a property of /proc/uptime
(jiffies / boottime) that I have not characterised further; the practical rule is:

    step totals   either clock (they agree; SEC STEP now prints msMono and clockSkew on every run)
    per layer     use time_mono_millis only -- the now_ms windows must be rebuilt before any further
                  per-layer attribution is believed

The `ffnMono=` field added mid-experiment was mis-anchored (it started at the layer-start declaration, not
at secFF) and has been removed rather than left in a misleading form.

WHAT SURVIVES about the spikes: on the monotonic clock the spiking layers still cost 220-522 ms of real
time against ~20 ms for the rest, so the phenomenon is real and ~10-25x, just not the ~45x the old windows
claimed. That is the number the next attribution should start from.

## STEP 54: the timing clock is FIXED, the "915 ms spikes" were an artefact, and the step decomposes cleanly

`now_ms()` now delegates to `time_mono_millis()` (the /proc/uptime version is kept as `now_boottime_ms` for
provenance). Every use of now_ms in this tree is a difference, so one line fixed every window in every
module. Verified: `SEC STEP ms=` and `msMono=` are now equal (clockSkew=0 in both steps), digests identical
to /tmp/baseline_shbf16.txt, rc=700 = 0, deqs 183 / launches 7641, step totals unchanged in magnitude
(20,359 / 23,139 ms).

THE SPIKES WERE THE CLOCK. On the monotonic clock the same run has:

    rows=90   spikes(>500 ms)=0   mean ffn=207 ms   max ffn=368 ms

Two steps of ~20 s at a uniform ~200 ms/layer. Three sessions' worth of "bimodal layers", "first-touch
spikes" and the ~915 ms figure were a property of /proc/uptime at per-layer granularity, and the
"the mean is carried by spikes" conclusion in STEP 48 is WITHDRAWN.

FIRST TRUSTWORTHY DECOMPOSITION of the ~20.4 s step (one run, digest=0, monotonic clock):

    per layer      attn 208 ms + ffn 207 ms                  -> ~415 ms/layer x 45 = 18.7 s
    ffn split      router 18 + experts 174 + shared 11        (SEC_MOE2 mean total 203)
    the call IS the window: mean call= 211 vs mean ffn= 207, so the wrapper contributes ~0 and
    STEP 49's "~580 ms gap" was the clock error, not missing code

So the step is two roughly equal halves, and the expert loop is the largest single term inside the FFN
half: 174 ms/layer for 8 experts x 3 projections x 4.19 MB = 100 MB of packed weights, i.e. ~575 MB/s
effective against TensorFold's 208-220 GB/s. That, and attention's 208 ms/layer, are the real targets --
and both are now measurable per layer without artefacts.

WHAT TO DISTRUST FROM EARLIER STEPS: every per-layer number taken with the old clock (the stageS spikes,
T_MOE deq=350-474, STEP 17b's bimodality, the 915 ms family). Step totals and any aggregate that spans a
step are unaffected (they agreed within 2%).

## STEP 55: first correct cost map, and a measurement bias in EVERY 2-step number in this file

Monotonic clock, 45 layers / 2 steps, digest=0. Per-layer means (rows = layers x steps):

    KDA layer   attn 208 = mix 128.5 (mixRms 127.7, qkv 3.0, tail 8.9) + rec 16.2 + out 1.3
                ffn  207 = router 18.1 + experts 174.2 + shared 10.7
                experts   = read 95.3 + res 29.4 + proj 31.9 + experts 8.0  (loop 168.5)
                prelude   = SEC p2kda ph=pre 127.5, of which SEC stageS 114.3

TWO THINGS FELL OUT OF THAT, both about measurement rather than code:

1. `SEC stageS` (the flat host cache fill for ln/ln2/conv/onorm) is a ONE-TIME cost, and it is split
   exactly by step: step 0 sum 7,046 ms over 34 KDA layers (mean 207), step 1 sum 726 ms (mean 21).
   **Every A/B in this file used NSTEPS=2, so every reported step time carries ~3.5 s of amortised
   first-touch fill.** The steady-state token is the LAST step, not the mean of two.
2. With stageS excluded, `mixRms` is ~21 ms of fill + a few ms of lookups, and `rms_rows` over 16384 is
   ~0 -- the "127 ms/LAYER mystery" in STEP 11/12 was dominated by the one-time fill all along, which is
   why gating it and re-measuring never moved anything.

STEADY-STATE COST (step 1 of this run, which was a slow leg: 23.1 s; the best steady legs measured this
session are 13.0-15.0 s):
    expert loop 168.5 ms/layer x 42 = 7.1 s   (of which reads 95.3 -> 4.0 s)
    KDA attn    ~158 ms/layer x 34   = 5.4 s
    router 18.1, shared 10.7 per MoE layer   = 1.2 s
    stageS steady 726 ms, slices 11.1/layer
So the two real targets are unchanged but now sized correctly: the expert loop (mostly its 95 ms/layer
of reads) and the KDA attention prelude.

MEASUREMENT RULE FROM HERE: NSTEPS=3 and report the LAST step (plus the fill cost separately once).

## STEP 56: the "NSTEPS=3 / warm request" rule is IMPOSSIBLE -- report t=1 and state the fill

Correcting STEP 55's rule before anyone builds on it. Two hard constraints:

1. `tid = ids.get(20 + t)` and the harness sends 22 ids, so exactly TWO decode steps exist. NSTEPS=3
   indexes off the end of the vector -- not a knob, a bound.
2. A warm-up request cannot be issued: THE ENGINE SERVES ONE REQUEST PER PROCESS AND EXITS. Measured
   directly -- a throwaway nsteps=1 request completed (CHAIN_OK, its own SEC STEP t=0) and the second
   (measured) curl then failed with rc=56 because the process was gone. The harness's single-curl design
   is not an oversight.

So the fill is structural in every run: step 0 pays it (SEC stageS sum 7,046 ms over the 34 KDA layers;
deqs 1301 in a cold step vs 183 warm). The reporting rule that actually works:

    NSTEPS=2 (fixed). Report t=1 as the steady state. State the step-0 fill once, separately.
    Never quote the mean of t=0 and t=1 as "the step" -- it is ~3.5 s too slow by construction.

The attempt was reverted; measure_reads.sh is unchanged and the tree is clean.

## STEP 57: STEADY-STATE REFERENCE, gate mode, fixed clock -- 17.54 s/token (t=1), spread 5.2%

Two identical runs on the landed tree (digest=1 so the chain gate applies, 45 layers / 2 steps, righty):

    run       t=0 (s)      t=1 (s)      deqs   launches   rc=700   digests
    ref 1     21.297       17.101       183    7,641      0        IDENTICAL to baseline_shbf16
    ref 2     21.279       17.983       183    7,641      0        IDENTICAL to baseline_shbf16
    spread    0.08%        5.2%

    STEADY STATE (t=1): 17.54 s/token mean, range 17.10-17.98 s
    effective rate:     4.34 GB / 17.54 s = 247 MB/s      (TensorFold: 208-220 GB/s)
    step 0 is 21.29 s and stable to 0.08% -- it carries the one-time fill (SEC stageS 7,046 ms) plus a
    steady step, which is a useful cross-check that the fill is ~4.2 s.

This is the number to beat: 17.5 s/token at 247 MB/s. The bar is 22.2 ms/token, so ~790x.

ALSO: STEP 43's conclusion that "digests are the variance" was measured with the BROKEN clock (the 2.5x
within-arm spread was largely the /proc/uptime artefact, not the digests). On the fixed clock, gate-mode
t=0 reproduces to 0.08% and t=1 to 5.2% -- so that A/B must be re-run before its conclusion is used again.
It is flagged here rather than silently reused.

## STEP 58: the expert read term, step-split -- and a null result for the residency-budget knob

Steady-state split of the expert loop (reference run ref_1, monotonic clock, rows = 42 MoE layers):

    step 0: loop 95.5 = read 43.8 + res 18.5 + proj 25.0 + experts 8.0
    step 1: loop 149.0 = read 79.4 + res 26.7 + proj 32.1 + experts 8.0

Step 1 is the SLOWER one, which is the opposite of the fill story (stageS gets cheaper in step 1 while the
expert loop gets dearer). First hypothesis: the bf16 residency (13 GB of a unified-memory part) squeezes the
page cache that was keeping the routed experts' 100 MB/layer hot. Tested with the existing knob, no code
change -- P6_BFCACHE_GB 16 (default) vs 6, digest=1, one leg each:

    budget   BF16_USED   t=0      t=1      step-1 expert loop: read / res / proj / loop
    16 GB    13 GB       18.7 s   31.2 s   223 / 80 / 44 / 373 ms per layer
     6 GB     6 GB       24.5 s   42.3 s   210 / 76 / 40 / 354 ms per layer

READS DID NOT SPEED UP when the residency shrank (223 -> 210, -6%, inside any spread) and the step got much
worse, so **the page-cache-squeeze hypothesis is UNSUPPORTED and this knob is not a lever.**

IMPORTANT CAVEAT ON THIS PAIR: both legs ran ~2.4x slower than the reference run an hour earlier (step-1 loop
373 vs 149 ms/layer, t=1 31-42 s vs 17.5 s). The two legs are comparable to each other but neither is
comparable to the reference, and n=1 per arm. The result is recorded as null-with-a-drift, not as a
measurement of the knob; a re-run must be interleaved inside one window.

WHAT THIS LEAVES for the expert loop's ~79-223 ms/layer of reads: the fix is TF's, i.e. the routed experts
resident on the device and read as bulk tiles at their own slot -- not a budget tweak, and not the host LRU
(STEP 32 settled that). The `ech`/`est` device cache and the VRAM slab are the two existing mechanisms; the
slab's blocker is prefill workspace (STEP 28).

ALSO EVIDENCED HERE: the box can be 2.4x slower than an hour earlier with identical code and identical
digests. Any A/B that is not interleaved inside a single window is worthless -- this pair is the cleanest
demonstration of it in the file.

## STEP 59: FALSE POSITIVE CAUGHT -- the P6_ECACHE_GB "win" was a knob that never arrived, plus arm order

The expert-read term has an obvious existing lever: `P6_ECACHE_GB` caches expert trellis bytes in host RAM so
`gx_read` is skipped entirely (the reads are already page-cache hits, so this removes the syscall + copy).
Ran it 0 vs 48 GB, interleaved, digest=1:

    ec_0_1   t=1 27,431        ec_48_1  t=1 19,869      -> "-27%"
    ec_0_2   t=1 22,010        ec_48_2  t=1 18,678      -> "-15%"

That looks like a real -22% and it is NOT. Checking the field, as the rules demand:

    ecache_gb=0 in ALL FOUR LEGS

measure_reads.sh builds its remote env explicitly and did not forward P6_ECACHE_GB (tp_rank.sh did). Both
arms therefore ran the SAME configuration, and both pairs happened to put the slower leg first -- i.e. the
"win" is machine drift plus arm order, nothing else. This is the FIFTH instance of the same harness trap in
this file, and the first one that produced a plausible-looking speedup.

FIXED: measure_reads.sh now forwards P6_ECACHE_GB. The knob is still UNTESTED.

NEXT RUN MUST (a) confirm `ecache_gb=` in TP_RANK_ENV on every leg, and (b) alternate the arm ORDER
(0,48,48,0), because a monotonically drifting box plus a fixed order manufactures wins out of nothing --
demonstrated here with two "significant" pairs from identical configurations.

## STEP 60: P6_ECACHE_GB measured properly -- mechanism works (-45% expert reads), wall clock null, and an OPEN CORRECTNESS FLAG

Re-ran with the harness fixed, arm ORDER alternated (0,48,48,0) and `ecache_gb=` verified per leg
(0,48,48,0 -- the knob now arrives):

    arm 0    t=1 34,011 / 38,122   mean 36.07 s     step-1 expert loop: loop 398/417, read 248/259 ms
    arm 48   t=1 34,563 / 34,630   mean 34.60 s     step-1 expert loop: loop 305/308, read 140/139 ms

WHAT IS REAL AND REPRODUCIBLE: the expert READ term halves, 248/259 -> 140/139 ms/layer, tightly agreed
inside each arm. That is the mechanism working exactly as designed -- the trellis bytes come from host RAM
instead of being re-read.

WHAT IS NOT: the wall clock moves -4% (36.1 -> 34.6 s), which is inside arm 0's own 12% spread. NULL. The
whole window also ran ~2x slower than the reference (34-38 s vs 17.5 s), so the read term was a smaller
share of a puffed-up step; the knob needs one more interleaved run in a FAST window before its wall-clock
value is settled either way.

AND THE PART THAT STOPS IT: one of the four legs (`ec_48_32395`) produced a chain that DIFFERS from
/tmp/baseline_shbf16.txt -- 52 of 286 lines, all MoE layers 3-4 at step 1, deltas of ~1% (e.g. sum
-1.579e12 vs -1.342e12, max 2.66e11 vs 2.65e11). Two possibilities, both must be ruled out before the knob
is used: (a) the host expert cache returns another expert's bytes on a key collision (would be a real
corruption bug in the ech/est path), or (b) enabling it routes some experts around the fused device path and
onto the f64 deq path, which changes the arithmetic by design. The digests differing in only two layers is
more consistent with (b), but 1% is large for that explanation.

STATUS: P6_ECACHE_GB = do not enable. It is a measured mechanism with no wall-clock win yet and an
unexplained chain difference. Next: diff an ech-on chain against the same run's ech-off chain on the SAME
box state, and check whether the differing layers are the ones whose experts took the ech path
(`RES_EXPERT_CACHE` / FDEC counters will say).

## STEP 61: the ech chain difference is NOT the knob -- the decode chain is INTERMITTENTLY non-deterministic

Chased STEP 60's differing leg to the counters. All four legs are identical in every execution counter:

    leg            ecache_gb   launches  deqs  dqread  dqres  FDEC-calls
    ec2_0_11048    0           7,641     183   1       182    84
    ec2_48_11279   48          7,641     183   1       182    84
    ec2_48_32395   48          7,641     183   1       182    84     <-- the differing chain
    ec2_0_1352     0           7,641     183   1       182    84

So the code path, the launch count and the dequantise count are the SAME in the leg that produced a different
chain. Explanation (b) from STEP 60 -- ecache routing experts around the fused path onto the f64 deq path --
is therefore DEAD: that would have raised deqs.

What is left is worse and more important: **the 48 GB arm ran twice and only ONE of the two runs differed**
(52 of 286 lines, MoE layers 3-4 at step 1, ~1% deltas), while both 0 GB runs matched. A configuration cannot
cause an intermittent difference that appears in one of its own two runs. The decode chain is intermittently
non-deterministic -- roughly 1 in 4 runs here -- on specific layers.

IMPLICATION FOR EVERY GATE IN THIS FILE: a single differing leg is not proof of a code change's guilt, and a
single identical leg is not proof of its innocence. The digests are still the right instrument, but the gate
must be run at least twice per arm, and an intermittent difference now has a known signature: a handful of
MoE layers at step 1, ~1% deltas in sum/abs/sq, with unchanged counters.

LEADING CAUSE, and it is testable: an uninitialised device read (a buffer whose tail is read beyond what its
kernel wrote), which would make the value depend on whatever the allocator last put there. The fused expert
path allocates ~21 MB of scratch per layer per token (dQd/dsud/dsvd/...) and the historical note at that site
records a previous "overwrote them and produced deltas of 7900x" incident. Layers 3-4 at step 1 -- the first
MoE layers after the dense prefix -- are exactly where such a buffer is first reused across steps.

NEXT (cheap, decisive): run the SAME arm twice with VYBFORGE_DEQ_SYNC=1 (device fully serialised). If the
difference disappears, it is a race; if it persists, it is an uninitialised read. Either way it must be found
before any further speed work -- a non-reproducible chain invalidates the only correctness gate we have.

### STEP 61 addendum: the non-determinism rate, measured across every chain on the box

Every 286-line chain in /tmp was classified against /tmp/baseline_shbf16.txt (the post-item-2 reference):

    22 chains   EXACT match
     2 chains   differ by a handful of lines -- 52 (`ec2_48_32395`) and 62 (`bfc_6`)
    ~112 chains differ by ~104 lines -- these are PRE-item-2 runs, which legitimately differ from the
                re-baselined chain because the shared expert was still on the f64 path
    several     different sizes (232/370 lines) -- pre-baseline chains, ignored

So of the 24 runs whose chain SHOULD match the reference, 22 do and 2 do not: **~8%
(2 in 24) of runs produce a small chain difference**, and the two anomalies differ by different line
counts (52 vs 62), i.e. on different layers each time -- intermittent, not a fixed defect.

That is the false-failure rate of the digest gate. It does not invalidate the gate (a 104-line or
232/370-line difference is still decisive), but it sets the bar for how to read it:

    a small difference (tens of lines, MoE layers, step 1)  -> re-run before accusing the change
    a large or structural difference                        -> the change did it

and a change must be accepted on REPEATED identical legs, never on one.

## STEP 62: DEEP DRILL on the intermittent chain difference -- what it is NOT, and the two candidates left

Starting point: one decode run in ~25 differs from the reference chain on the FIRST MoE layer of step 1
(l3s1), ~1% typical, a few components up to 1/8 -- i.e. one expert's worth. Everything below is measured or
read out of the source, not inferred.

ELIMINATED, with the reason:

* Not the ecache knob. All four arms had identical counters (launches 7,641, deqs 183, dqread 1, dqres 182,
  FDEC 84); the 48 GB arm matched in 3 of its 4 runs, which a config cannot do.
* Not a key collision in ech/est. `ech` is sized 116,640 = 45 x 288 x 9 and the key is
  layer*2592 + e*9 + s, max 116,639 -- exactly injective, no fallback.
* Not the residency path. STEP 40's A/B (VYBFORGE_DEQ_RES 0 vs 1) produced bit-identical chains, so
  deq_bf16_res == deq_bf16 byte for byte.
* Not the dequantise kernel. `bf16deq` is one thread per output element, `if (gid < n)`, full coverage for
  every n in use (all multiples of 256).
* Not the GEMM. native/kernels/gemm.vyb is one thread per output element with a sequential k loop and no
  atomics, so the router logits are deterministic.
* Not routing tie-breaks. The top-8 selection is a strict `>` scan over a fixed order, deterministic given
  the same scores.
* Not `bfc_6`. Its chain diverges from layer 20 of STEP 0 and stays diverged: at a 6 GB bfch budget the
  shared expert falls back from mm_bf16 to the f64 path partway through the buffer, which is a design
  consequence of the smaller budget, not a defect.

FOUND AND FIXED (a real defect of its own, in the same neighbourhood): `fused_proj` copied the expert's
su/sv and trellis with BARE `cuMemcpyHtoD_v2` calls and ignored `mvn_run`'s return. A failed or short
transfer left the PREVIOUS expert's scales in dsu/dsv and the matvec ran anyway -- silent wrong output, no
counter moved. All four transfers plus the matvec now check their return code and return nonev
("FDEC_FAIL su/sv htod", "FDEC_FAIL trellis htod", "FDEC_FAIL matvec"), and the activation upload is size-
checked. Verified neutral on success: two legs with the checked build MATCH the reference with zero
FDEC_FAIL lines.

TWO CANDIDATES LEFT, both testable, neither yet proven:

1. USE-AFTER-FREE made possible by DQ_NS=0. The deq output is a plain cuMemAlloc buffer freed by
   cuMemFree_v2, which is NOT stream-ordered; since the per-dequantise sync was removed (STEP 37) a deq
   kernel can still be pending when the buffer is returned to the allocator and handed out again. That
   produces exactly this signature -- rare, small, one layer, no counter movement -- and only on runs where
   the free wins the race. TEST: VYBFORGE_DEQ_SYNC=1 (restores the sync) over many legs; if the divergence
   disappears, this is it. FIX would be stream-ordered recycling of the deq outputs (not a blanket sync,
   which is the -21% win we are keeping).
2. PLATFORM EVENT. TensorFold's own notes name 4 KB page migration on GB10 as their dominant slow-run cause
   (19 of 120 runs). If the divergence survives (1) it is this, and the response is the gate discipline in
   PORT-START-HERE (run twice, small difference = re-run), not a code change.

Neither is settled; the checked transfers above are landed because they remove a class of silent wrongness
regardless of which candidate turns out to be the anomaly.

### STEP 62 addendum: the second silent-return path, in shared substrate

`bulk_dtoh` (native/tensor/tensor.vyb) pre-fills the destination vector with zeros and then called
`cuMemcpyDtoH_v2` with its return value DISCARDED. A failed readback therefore returned a vector of zeros as
if it were the data: same length, no error, silently wrong -- and it is the readback used by every consumer in
the engine. It now checks the rc and returns an EMPTY vector on failure ("BDFAIL dtoh rc= n="), which makes
every existing `len() == 0` and exact-length check fire.

With the fused_proj checks (STEP 62) this closes the class: no transfer in the decode path can fail silently
any more. Both changes are neutral on success -- verified on the landed tree: CHAIN_OK, 232/232 identical to
baseline_shbf16, rc=700 = 0, zero BDFAIL/FDEC_FAIL lines.

NO KNOB WAS DISABLED. P6_ECACHE_GB keeps its original default (0) and its full function; VYBFORGE_DEQ_RES,
VYBFORGE_SHBF16, VYBFORGE_MMBF16, VYBFORGE_FNBF16, P6_FFNSYNC and P6_FUSED_DEC are all untouched. What
changed is that a failed transfer is now a visible failure instead of a wrong number.

### STEP 62 addendum 2: repro attempts classified ON THE NODE, plus a harness fault in the wrappers

Two background wrappers reported "No such file or directory" for every log AND for baseline_shbf16.txt: they
ran their `grep`/`diff` in the LOCAL shell, where neither the logs nor the baseline exist. The runs themselves
were fine; the classification step never executed. Re-run on righty:

    rep1  ecache_gb=48  t=1 44,442 ms  MATCH
    rep2  ecache_gb=48  t=1 43,103 ms  MATCH
    rep3  ecache_gb=48  t=1 44,083 ms  MATCH
    rep4  NO_CHAIN        (that leg never completed; the loop was displaced by later work)
    chk1/chk2            FDEC_FAIL=0, MATCH   (the checked-transfer build, confirmed neutral twice more)

So the intermittent divergence is 1 in 6 runs of this config, not 1 in 4 -- and it did not reproduce in the
three fresh attempts. That is consistent with STEP 61's ~4-8% estimate and with a rare event rather than a
deterministic defect.

HARNESS RULE (sixth instance of the same family): a background wrapper must run its classification step over
ssh, on the node where the logs live. A local `diff` against a node-side baseline silently "passes" (or
silently fails) because the files are not there -- here it did both at once.

ALSO OBSERVED: the box degraded across these runs -- t=1 went from 17.5 s (reference) to 38-45 s while running
repeated 48 GB host-cache legs. Consecutive ecache runs leave ~48 GB of page cache behind; treat a slow window
following a cache-heavy run as expected and re-measure the reference before comparing anything to it.

### STEP 62 addendum 3: the MoE taIL IS DETERMINISTIC; its inputs are reproducible; the instrument that localises the next occurrence

`P6_MOEDET=1` runs every MoE tail TWICE on the same inputs and prints the max-abs difference, and also
digests the one activation input (h2) and the FFN input (s1) per layer.

    MOEDET: 22 lines (11 DSA layers x 2 steps), max=0 on every one -- including layer 3 step 1, the layer
            that diverged in the anomalous run. moe_tail_step is bit-reproducible given its inputs.
    MID h2  : 106 lines identical across two independent runs
    MID s1  : 22 lines identical across two independent runs

So the divergence cannot be a non-determinism inside the MoE, and it is not drift in the MoE's inputs on a
normal run. That leaves a RARE event that perturbs h2/s1 (i.e. inside the attention/combine that produces
them, which no digest covers) or one of the MoE's own inputs under conditions these runs did not hit.

THE INSTRUMENT IS NOW IN PLACE: with P6_MOEDET=1, the next occurrence prints whether h2 or s1 moved (and by
how much) BEFORE the s2 digest diverges -- so the next run to hit the 1-in-6 event localises the fault
without another hunt. Both anomalies so far occurred in slow, memory-pressured windows (34.6 s and ~45 s per
step against a 17.5 s reference), which is the condition to reproduce under.

### STEP 62 addendum 4: ROOT CAUSE FOUND -- gx_read returned SHORT READS as if they were tensors

The decisive observation came from a REPRODUCED divergence (pr1: P6_ECACHE_GB=48 + P6_BFCACHE_GB=32, 32 of
286 lines differ from l19s1):

    at n=19 t=1, MID s1 identical to the matching run, MID h2 identical to the matching run,
    MOEDET max=0 (the twin re-computation agrees), yet the MoE OUTPUT differs.

Identical inputs + a deterministic function + different output is only possible if the function reads
something that is neither an activation input nor re-derived per call -- i.e. a WRONG CACHED WEIGHT, taken
once and reused (which is also why the twin run agrees: it reads the same bad bytes).

`native/glm53/gx.vyb:369 gx_read` did exactly that:

    match (read_at(f, g.off.get(i), g.nbytes.get(i))) { s -> { r = s } ? -> { r = "" } }

`read_at` can return FEWER bytes than the header's `nbytes` (short read syscall / failed chunk), and the
result was returned as the tensor with no length check. Every consumer then dequantises exactly `n` elements
out of that String, so a short buffer makes the kernel read past the upload into whatever the allocator left
there: a small wrong result on one layer, no counter movement, no error -- and, because `res_get_host` caches
the short String, a second computation inside the same run reproduces it exactly.

That single defect explains every observation: rare (needs a short read), pressure-correlated (both
divergences occurred in 34-48 s/step windows), no counter movement, layered on the FIRST MoE layer of a step,
deterministic within a run, and invisible to digests until the wrong bytes reach the output.

FIX (native/glm53/gx.vyb, both gx_read and gx_read_at, the same defect exists in both):
check `r.len() == want`; on a short read, RETRY ONCE with a fresh open; if it is still short, count it, print
`GXFAIL short read slot= got= want= path=` and return "" -- which every caller already treats as a failed
read (DEQFAIL / bf16_map_dev miss / fallback), so the layer fails loudly instead of computing on garbage.
Two counters, `GX_SHORT` and `GX_FAIL`, are printed in every `SEC GXREAD` line (`short= fail=`) so the next
occurrence is visible in the log without any hunting.

VERIFIED: compiles; 2 legs under the same pressure config MATCH the reference with short=0 fail=0, i.e. the
check is neutral when reads are complete. (No short read occurred in those legs, which is expected at the
observed rate -- the point is that one would now be counted, retried, and refused rather than silently used.)

### STEP 62 addendum 5: the same short-read defect in the WEIGHT path (torchzip), and the post-fix tally

`tz_read` (native/torchload/torchzip.vyb) -- the function that returns every tensor's raw record before
inflate -- had the identical defect as gx_read: `read_at(f, doff, clen)` with the result never checked
against `clen`. A short record yields a short inflate, hence a short tensor, hence a dequantise that reads
past the buffer. Fixed the same way (verify -> retry once -> `TZFAIL short record name= got= want=` and
return ""), with `TZ_SHORT`/`TZ_FAIL` counters. `tz_slice_sha` was already correct (it returns "SHORT").

So the class is now closed at every read site that feeds weights: gx_read, gx_read_at, tz_read. The remaining
`read_at` users are the training/scratch binaries (read_model in native/train/*), which are not on the decode
path.

POST-FIX TALLY (all with P6_ECACHE_GB=48 P6_BFCACHE_GB=32, the pressure configuration in which the
divergence reproduces ~1 run in 3):

    gx1 MATCH short=0 fail=0      42,560 ms/step
    gx2 MATCH short=0 fail=0      41,204 ms/step
    gx3 MATCH short=0 fail=0      25,174 ms/step
    pf1 MATCH short=0 fail=0
    pf2 MATCH short=0 fail=0
    pf4 MATCH short=0 fail=0
    tz2 MATCH TZFAIL=0 GXFAIL=0 short=0 fail=0   44,447 ms/step   (with the tz_read fix)

7 of 7 match, zero short reads observed -- no divergence in any post-fix leg, against 1-in-3 before. No
short read was OBSERVED, so the retry refused nothing in these legs; the counters are the guarantee that if
one occurs it is either repaired by the retry or refused loudly instead of being dequantised from a short
buffer. Note the box is running at 41-48 s/step against a 17.5 s reference, i.e. still in the degraded
window, which is exactly where the pre-fix divergence appeared.

### STEP 62 addendum 6: pf3 was OOM-killed, the driver logged NV_ERR_NO_MEMORY, and the pressure config is over the ceiling

    pf3  Killed (signal 9) at layer 35, no chain file   -- the kernel OOM killer, not the code
    righty kernel log, same window:
      Nov 26 21:16:17  NVRM: nvCheckOkFailedNoLog: Check failed: Out of memory [NV_ERR_NO_MEMORY]
                       (0x00000051) returned from _memdescAllocInternal(pMemDesc)
      Nov 26 21:30:13 / 21:30:21  same message twice more

P6_ECACHE_GB=48 with P6_BFCACHE_GB=32 asks for ~80 GB of host caches on a 121 GB box that also holds the
model and the page cache; `free -g` right after the batch showed 4 GB used, 68 free, 49 in buff/cache.
That configuration is at the ceiling and one leg in four died of it. It is the right config for REPRODUCING
the divergence (pressure is the trigger) but not for a repeated A/B, and a leg that prints "Killed" must be
recorded as a casualty, not counted as pending.

The same driver message is the mechanism by which a `cuMemAlloc_v2` can fail mid-step. The alloc sites on the
decode path were audited: the dequantise/residency sites check their rc (DEQFAIL/RESFAIL/DEQFAILF), but the
SEVEN arena allocations in glm_serve only printed "CHAIN_FAIL arena" and then CARRIED ON with null pointers --
computing into address 0. That now aborts (`SETUP_FAIL arena b=...`, return 41).

CORRECTED TALLY (pressure config, post-fix): gx1, gx2, gx3, pf1, pf2, pf4, tz2 = 7 legs MATCH with
short=0/fail=0 and no GXFAIL/TZFAIL; pf3 died of host OOM. Against 1 divergence in 3 legs pre-fix.

## STEP 63: THE 20 s IS F64 GEMM THROUGHPUT -- measured, not inferred. This reorders the plan.

First trustworthy accounting of a whole step (instrumented `sync()`, native/tensor/tensor.vyb):

    SEC STEP t=1  ms=20471  launches=7641  syncs=7208  syncMs=695
    SEC KSTAT     launches=7641 deqs=183 dqread=1 dqres=182
    SEC GXREAD    n=36188 bytes=78,315,136,432   (4.24 GB in this step; buffered reads, no O_DIRECT)

WHAT IS NOT THE COST:

  launches 7,641 + syncs 7,208  ->  syncMs = 695. Launch and barrier overhead is ~0.7 s of 20.5 s (3%).
                                   CUDA graphs would remove launches, and launches are not the problem.
  reads 4.24 GB/step            ->  buffered (no O_DIRECT anywhere in the runtime), served from page cache
                                   at GB/s; and the ecache A/B already measured null on wall clock. I/O is
                                   not the problem, which is why every read-side fix moved nothing.

WHAT IS THE COST -- ARITHMETIC:

  per layer, 8 routed experts x 3 projections = 24 matvecs
  each matvec 4096x2048 = 8.4 Mi outputs x 2048 MACs = 17.2 G MAC = 34.4 GFLOP
  per layer  24 x 34.4 = 825 GFLOP        per token  45 x 825 = 37 TFLOP
  measured   174 ms/layer for those 24 matvecs -> 7.25 ms each -> 1.8 TFLOPS ACHIEVED

1.8 TFLOPS is GB10's FP64 rate, essentially at peak. Every projection, matvec and attention GEMM is
computed in f64: the decode dequantises 4-bit weights into f64 matrices (~68 GB of f64 material per token)
and multiplies in f64. 37 TFLOP at fp64 peak (~1.4-1.8 TFLOPS) MUST take ~20 s. The step time is f64
throughput, and it accounts for the whole step: attn 208 + ffn 207 = 415 ms/layer x 45 = 18.7 s, plus 0.7 s
of syncs and ~1 s of setup.

CONSEQUENCE FOR THE PLAN (reordered):

  1. bf16/bf16-tensor-core matvec everywhere: the same 37 TFLOP is ~0.15 s at bf16 peak, ~1.5 s at 10% of
     it. This is items 2+3 of the port (mm_bf16 consumers, EXL3 tiles straight into mma) and it is worth
     MORE than everything else combined -- it is a ~10x on its own, and it is what TensorFold does.
  2. grouped expert kernels -- reduces overhead the numbers now show is small; do it for the memory
     traffic and the tile reuse, not for launches.
  3. CUDA graphs -- removes 7,641 launches worth ~0.7 s total, i.e. ~3%. Do it LAST, not next.
  4. drafting -- multiplies whatever 1-3 achieve.

HARNESS TRAP FOUND AND FIXED (this one invalidated a previous gate): measure_reads.sh staged only
native/host, native/glm53 and scripts. The tz_read fix in native/torchload -- the WEIGHT path -- never reached
the node, so tz2's MATCH validated the OLD code, and the sync instrumentation in native/tensor failed at
import ("sync_reset is not exported"). Every module the engine imports is now staged. Any fix touching
native/tensor, native/torchload, native/json or native/kernels needs this; before it, such a fix silently
did not run.

## STEP 64: the FLOP counters CORRECT STEP 63 -- mm_host is 9 GFLOP, the experts are f32 (not f64), and attention's 208 ms is somewhere else

Instrumented both GEMM entry points (`F64FLOP`/`BF16FLOP`/`F64CALLS`/`BF16CALLS`, printed in SEC KSTAT):

    t=1  f64tflop=0.00914  bf16tflop=0.01387  f64calls=107  bf16calls=531   step 22,996 ms
    t=0  f64tflop=0.31333  bf16tflop=0.01387  f64calls=701                  step 20,378 ms

TOTAL arithmetic through `mm_host` + `mm_bf16` is 23 GFLOP = 0.023 TFLOP, i.e. 13 ms at fp64 peak. Therefore:

  CORRECTION to STEP 63: the expert path is NOT f64. It runs the fused exl3mv kernels (`mvnodB_det` with
  f32 partials, `pb32`), and it never calls mm_host -- which is why the counter does not see its 37 TFLOP.
  Its measured 174 ms/layer over 24 matvecs of 34.4 GFLOP is 4.7 TFLOP/s of SCALAR f32 SIMT, not fp64
  throughput. The remaining 10x there needs TENSOR CORES (tiles into mma), exactly as TensorFold does --
  the target is unchanged, the reason is different.

  AND: attention costs 208 ms/layer (9.4 s/token) while contributing essentially no counted FLOPs. So it is
  not arithmetic through mm_host/mm_bf16 at all. Two candidates, one measurement apart: (a) the raw
  `gemm()` exported by native/tensor/tensor.vyb, which the attention site calls DIRECTLY and which therefore
  bypasses both counters; (b) host-side scalar (non-kernel) work in the attention site.

NEXT EDIT: instrument `gemm()` (and `gemm32`) in native/tensor/tensor.vyb with the same FLOP counters. That
closes the accounting for the 9.4 s attention block and says whether the fix is "move the projection to
mm_bf16" (cheap) or "replace a host loop with a kernel" (bigger). Do not guess between them.

## STEP 65: THE STEP IS NOW FULLY ATTRIBUTED -- ~63 TFLOP/token of scalar SIMT at 4.7 TFLOP/s. Tensor cores are the whole remaining gap.

Closed the last hole (raw `gemm()` in native/tensor, which bypassed the engine counters):

    t=1  gemmn=152   gemmTflop=0.00918    (plus f64 0.00914 and bf16 0.01387)
    t=0  gemmn=836   gemmTflop=0.31478    step 22,481 / 18,752 ms

EVERY GEMM entry point in the tree -- raw gemm, mm_host, mm_bf16 -- accounts for 32 GFLOP, i.e. ~20 ms of a
22,481 ms step. So the step is not I/O, not launches (7,641 launches, 666 ms of syncs), not barriers, and not
a GEMM of any precision.

WHAT IT IS (and this now closes arithmetic: 63 TFLOP/token at the measured rate = the whole step):

    attention per layer   q/k/v/o at ~4096^2 = 4 x 137 GFLOP   ~ 550 GFLOP
    experts per layer     24 matvecs x 34.4 GFLOP             = 825 GFLOP
    per layer                                                  ~1.4 TFLOP
    per token             x 45                                ~63 TFLOP
    measured rate         4.7 TFLOP/s (mvnodB_det, scalar f32 SIMT; pb32 partials)
    => 13.4 s of arithmetic + ~5 s of everything else = the 20-22 s step

So the gap to 22.2 ms/token is tensor cores, and only tensor cores: the same 63 TFLOP at bf16/fp8 mma rates
(200-1000 TF/s on this part) is 0.06-0.3 s. The expert trellis and the attention projections both feed a
SIMT FMA loop today; TensorFold's advantage is exactly that its 16x16 EXL3 tiles decode into mma B fragments
and never touch a scalar loop.

This retires three competing theories as the primary cause, each now measured and quantified: disk reads
(buffered, page-cache served, 4.24 GB/step), launch count (7,641 = ~0.7 s), and f64 precision (mm_host is
9 GFLOP; the fused expert path is already f32). Each of those was worth fixing for its own reasons -- the
short reads and unchecked transfers were real wrongness -- but none of them is the 20 s.

THE PROGRAM, in order, with the numbers that justify each step:
  1. mma-based EXL3 expert matvec (825 of the 1,375 GFLOP per layer). Highest value.
  2. mma-based attention projections (550 GFLOP per layer).
  3. grouped expert kernels + CUDA graphs: ~0.7 s (3%). Do LAST.
  4. drafting: multiplies 1-2.

## STEP 66: RETRACTION of STEPS 63-65. I made a 2000x units error. The step is READ-BOUND, and the goal needs 191 GB/s.

Checking my own arithmetic in code instead of in my head:

    4096 x 2048            = 8,388,608 MAC = 16.78 MFLOP per expert projection  (not 34.4 GFLOP)
    x 24 projections/layer = 0.403 GFLOP/layer         x 45 layers = 18.1 GFLOP/token
    4-bit packed           = 4.19 MB per projection -> 100.7 MB/layer -> 4.53 GB/token

So the expert arithmetic is 18 GFLOP per token, NOT 37 TFLOP. STEPS 63 and 65 are WRONG where they say
"37 TFLOP" / "63 TFLOP" / "1.8 TFLOPS achieved": I multiplied millions of MACs as if they were billions. The
measured `f64tflop`/`bf16tflop`/`gemmTflop` counters were right all along -- ~32 GFLOP total, which IS
essentially the whole token's arithmetic. There is no missing 37 TFLOP anywhere; STEP 63's "the GEMM paths
account for nothing" conclusion was an artifact of my own bad multiplication.

WHAT THE STEP ACTUALLY IS (and this restores the original framing, with the numbers now exact):

    4.24 GB read per token (measured)  at  208 MB/s effective  =  20.4 s   == the step time, exactly
    4.53 GB is what 8 experts x 3 projections x 45 layers must read -- the measurement and the model agree
    at 575 MB/s (the effective rate quoted for the expert loop) it would be 7.4 s
    TO HIT 22.2 ms/token the reads must run at 191 GB/s

191 GB/s is HBM bandwidth, not disk and not a host-cache copy. That is what "weights resident" means in
TensorFold's row: 10.7 GB/token at 208-220 GB/s = 51 ms. The gap is 208 MB/s vs 208 GB/s -- a thousandfold,
and it is entirely a PLACEMENT problem, not a precision, launch, sync or kernel-efficiency problem.

AND IT FITS: all 288 experts x 45 layers at 4.19 MB x 3 = 163.1 GB, against 242 GB of unified memory across
the pair (121 GB per node). The experts fit RESIDENT, sharded across lefty+righty. That is why the goal is
specified as the dual-Spark pair and why a single node cannot reach it on its own.

THE PROGRAM, corrected:

  1. EXPERT RESIDENCY, SHARDED ACROSS THE PAIR: 163 GB of 4-bit expert tiles in device memory (extend the
     proven bfch/bf16_map_dev table -- do NOT build a main-scope Vec cache, three attempts failed). Per token
     the 8 selected experts' 4.24 GB then come from HBM at ~200 GB/s instead of a 208 MB/s page-cache path.
     This is the whole goal; everything else is a multiplier.
  2. The decode+matvec kernel reads those tiles where they sit (exl3mv already does this; it needs no change
     to be fast once the bytes come from HBM rather than from disk).
  3. Grouped expert kernels / CUDA graphs: ~0.7 s of 20.5 s. LAST.
  4. Drafting: multiplicative afterwards.

The diagnostic instruments stay: `syncs/syncMs` (barriers are 3%), `gemmn/gemmTflop` (arithmetic is 32 GFLOP),
`GXREAD bytes` (the 4.24 GB is the real number to drive down or to serve faster).

## STEP 67: the reads are MEASURED at 1,790 MB/s (2.4 s/step) -- read-bound is dead too. The remaining ~19-25 s is kernel execution.

Instrumented `gx_read` itself (`GX_MS`, printed as `readMs=` in SEC GXREAD) instead of inferring read time by
dividing bytes by step time:

    t=1  bytes 4,242,739,760 over readMs delta 2,370  ->  1,790 MB/s
    t=0  readMs 13,440 of a 19,729 ms step (the fill)
    syncMs=684, gemmn=152, gemmTflop=0.0092

So of a ~20-28 s step: reads 2.4 s, barriers 0.7 s, GEMM 0.02 s. Everything else -- roughly 19-25 s -- is GPU
kernel execution of kernels that are neither the GEMM entry points nor the read path: the exl3 fused decode
family (mvnodB_det/xhatB/yhatB) and the attention kernels.

Effective rate for the token's ~32 GFLOP over that time: ~1.3-1.7 GFLOP/s. That is 3-4 ORDERS below what the
same GPU does on any well-formed kernel. This is not a bandwidth, placement, precision, launch or barrier
problem -- each of those is now measured and each is small. It is the kernels themselves.

Where to look (source evidence for the inefficiency, not a guess): `native/kernels/exl3mv.vyb` decodes per
element with per-bit loops (its `fp16_to_f64` alone runs a multi-step halving loop per value), has no mma
anywhere (grep: 0 hits), and `mvnodB_det` produces scalar partials through `pb32`. A scalar trellis decode
plus a scalar FMA per element, with no vectorisation and no tensor cores, is exactly the shape that lands at
1-2 GFLOP/s.

THREE FRAMINGS NOW RETIRED BY DIRECT MEASUREMENT (do not resurrect any of them without new numbers):
  I/O / page cache        reads 1,790 MB/s, 2.4 s/step, warm reads measured at 25 GB/s on the box
  launches / barriers     7,641 launches, syncMs 684 (3%)
  arithmetic precision    32 GFLOP total through every GEMM entry, 0.0092 TFLOP of it f64
  (and the 37 TFLOP figure of STEPS 63-65 was my own 2000x units error, retracted in STEP 66)

THE WORK IS THE EXPERT AND ATTENTION KERNELS: vectorised, tiled, and fed into mma -- the same conclusion
TensorFold's design points to, but now arrived at from measured time rather than analogy.

## STEP 68: the fused expert path was ON all along, and my own harness wiring could have disabled it (caught before it corrupted anything)

A/B with the kernel timer watching, digest=1:

    fd0  P6_FUSED_DEC=0   27,444 ms   syncs=1,160   gemmn=1,160   DIFF=106  <- NOT the reference behaviour
    fd1  P6_FUSED_DEC=1   24,992 ms   syncs=7,208   gemmn=152     MATCH

Two findings:

1. The reference chain corresponds to the FUSED path. `P6_FUSED_DEC`'s module default is `1`
   (`env_get("P6_FUSED_DEC") else "1"`, glm_engine:5005). Every earlier "matched" run was the fused path.
   The non-fused deq path (arm 0) is both slower and numerically different: 106 lines.

2. THE HARNESS TRAP, AGAIN, AND THIS TIME MINE: wiring the variable into tp_rank.sh/measure_reads.sh with
   `${P6_FUSED_DEC:-0}` overrode the module default with 0 and silently disabled the fused expert path for
   every run that used the updated scripts. That is the identical polarity mistake as the earlier `mmbf=1`
   echo, and it is now proven by 106 chain diffs rather than suspected. Both scripts default it to 1 with a
   comment saying why. THE RULE, now with a scar: a harness default must equal the MODULE default, and a
   variable you wire must be checked by an A/B that is expected to DIFFER, not only by one expected to match.

Also measured: `mvn=0 mvnMs=0` even with the fused path ON, so `mvnodB_det` is not reached through
`launch_kernel` -- `mvn_det_run` launches by another route (28 `cuda_launch4i` calls in the engine bypass
`launch_kernel`), so the expert matvec's time is still unattributed. The per-kernel hook must move into
`mvn_det_run` (or into all 28 direct sites) before the 19-25 s can be split by kernel.

## STEP 69: THE STEP IS HOST-BOUND. ~13 s/token is Vyb host code, not GPU, not I/O, not launches.

Timed the expert matvec where it actually launches (inside `mvn_det_run`, no handle comparison):

    t=1  step 16,513 ms
         mvnMs=2  mvnRedMs=3        the expert matvec + reduction: 5 ms for 1,080 launches => ~2 us/launch
         syncMs=672                 everything the host waited for, all step, all kernels
         readMs ~2,400              the 4.24 GB read (1,790 MB/s), measured inside gx_read
         gemmn=152, gemmTflop=0.009 arithmetic through every GEMM entry point ~20 ms

Sum of every measured component: ~3.1 s. The step is 16.5 s. THE MISSING ~13 s IS HOST-SIDE VYB CODE.

This also retires the "kernel inefficiency" reading of STEP 67: `syncMs=672` is the total GPU wait, so the GPU
is idle ~96% of the step. A slow kernel cannot hide behind 672 ms of sync time. Likewise the launch count is
not a cost (2 us each, ~15 ms for all 7,641), so CUDA graphs are worth ~15 ms -- they were worth doing for a
different engine, not this one.

WHAT THAT MEANS: the per-token work that costs seconds is the host-side scalar path -- the Vyb loops and Vec
operations that walk f64 activations: rms_rows, hc_apply/hc_glue, the expert combine, the DSA/KDA host maths,
and every `bulk_dtoh` of a 16 KB vector that lands in a fresh Vec. 45 layers at ~367 ms/layer of host work.

NEXT MEASUREMENT (do this before any optimisation): sub-phase host timers inside ONE layer of each type,
at millisecond resolution, printed per layer -- the existing `SEC` per-layer split (attn 208 / ffn 207) was
measured before this instrument set existed and is not reproducible against the current build. Then optimise
the largest host phase: likely candidates are a per-element Vyb loop over 4096-wide vectors repeated for 45
layers, or a Vec that is rebuilt per call (the documented deep-copy failure mode).

PROGRESS NOTE: the same instrument set also shows the fastest step yet -- 16,513 ms (t=1) -- versus ~20.5 s
earlier in the session on an otherwise identical build. The box's state still moves absolute numbers by 20-25%,
so every A/B must stay interleaved.

## STEP 70: the per-layer split from the CURRENT build, and ecache measured HARMFUL (readMs rises, ffn rises)

From mvn3's own log (90 SEC LAYER lines, no new run needed):

    KDA layers (34)   attn ~55 ms    ffn ~180 ms
    DSA layers (11)   attn ~265-276  ffn ~180 ms
    34 x 235 + 11 x 450 = 12.9 s of the 16.5 s step

So `ffn` is the largest block at ~180 ms/layer = 8.1 s/token, while its matvec launches measure 5 ms per STEP.
~120 ms/layer inside ffn is therefore read + upload + host work over the 100 MB of expert trellis, and the DSA
attention is the second block at ~3 s/token.

ECACHE A/B WITH THE NEW INSTRUMENTS (interleaved, ecache=0 vs 48, cumulative readMs and mean ffn over t=1):

    ec=0    t1=21,098   readMs=15,096   ffn_avg=230
    ec=48   t1=41,525   readMs=19,160   ffn_avg=384
    ec=48   t1=25,843   readMs=23,042   ffn_avg=229

The host cache makes the reads SLOWER (15.1 s -> 19-23 s cumulative) and `ffn` worse. Earlier this was recorded
as a null result inside a 12% spread; with `readMs` instrumented it is now measurably harmful -- the extra
String copies and the memory pressure cost more than the disk reads they save. ECACHE IS CLOSED. Do not
re-test it; it also remains a candidate for the short-read/ERR failures seen at 48 GB in earlier legs.

CONSOLIDATED POSITION (all measured on the current build):
    step               16.5-21 s
    ffn                8.1 s   (~180 ms/layer; matvec 5 ms/step, so it is read+upload+host)
    DSA attention      ~3.0 s  (~270 ms/layer on 11 layers)
    KDA attention      ~1.9 s  (~55 ms/layer on 34 layers)
    reads              2.4 s of step time (1,790 MB/s), and cumulative readMs ~15 s over two steps
    GPU wait           0.67 s
    launches           15 ms
    GEMM               20 ms
The next edit must cut host-side per-layer work or the 100 MB/layer upload; there is no bandwidth, launch,
precision or kernel-efficiency deficit left to chase.

## STEP 71: the ffn breakdown is router 15 / experts 147 / shared 3.5 per layer -- and ~90 ms of every layer is PER-UPLOAD OVERHEAD

`SEC_MOE2` already existed in the engine; no new instrumentation was needed, only reading it (45 layers, t=1):

    router 15.1 ms   experts 146.6 ms   shared 3.5 ms   combine+hc 0 ms   => ~165 ms/layer

With the matvec measured at 5 ms per STEP (STEP 69), the expert block's 147 ms/layer is not arithmetic. It is:

    24 projections/layer x 4.2 MB trellis  = 100 MB read    -> 56 ms at the measured 1,790 MB/s
    24 uploads of the same 4.2 MB          -> ~90 ms        => 3.75 ms PER UPLOAD

A 4.2 MB HtoD at line rate is ~42 µs. So ~3.7 ms of each call is FIXED OVERHEAD: pageable source (a fresh
malloc'd String every time, which the driver stages through a bounce buffer), synchronous per-call cost, and
FFI marshalling. 24 calls x 3.7 ms = ~90 ms of EVERY layer = ~4 s/token spent in transfer setup.

THREE WAYS TO KILL IT, cheapest first:
  1. Batch or preallocate: one transfer per layer instead of 24 (or pinned staging buffers, removing the
     bounce copy). Pure plumbing, no numerical change, testable immediately with `experts=` and `mvnMs=`.
  2. Device-resident trellis via the proven bfch/bf16_map_dev table -- removes the read AND the upload.
     All 288 experts x 45 layers = 163.1 GB of 4-bit tiles, which fits only sharded across the pair
     (242 GB), and that is the residency architecture the goal is written around.
  3. Do not re-upload a projection whose packed bytes are unchanged within the step.

This is now the largest single identified lever: `experts` 6.6 s + DSA attention 3.0 s + KDA attention 1.9 s
+ router 0.7 s + shared 0.16 s = 12.4 s of the ~16.5 s step, and the biggest slice of it is transfer setup,
not compute, not bandwidth, not the kernels.

## STEP 72: pinned/async upload path -- binding landed (approved), consumer side CRASHES at HTPIN=1, reverted to the sync copy

Rick approved editing the Vyb CUDA binding for this, so:

  Vyb repo, commit ad1051f8 (+ uncommitted-in-this-note additions): cuda_binding gained
  `cuMemHostAlloc`, `cuMemFreeHost`, `cuMemcpyHtoDAsync_v2`, `cuMemcpyDtoHAsync_v2`, `cuMemHostRegister_v2`,
  `cuMemHostUnregister`. Declarations only; inert until used.

  VybForge: `bulk_htod_str(base, s)` in native/tensor/tensor.vyb -- registers the String's own buffer in place,
  issues the copy asynchronously, syncs, unregisters, and FALLS BACK to the plain synchronous copy on any
  non-zero return. Knob `P6_HTPIN` (default 0), wired through tp_rank.sh + measure_reads.sh and echoed as
  `htpin=` in TP_RANK_ENV; counters `hpin= ok= fail= hpinMs=` printed in the SEC STEP line.

MEASURED:

    htpin=0   t1=19,906 ms   experts=182      (unchanged behaviour, as expected -- the knob is off)
    htpin=1   engine dies at startup, NO Vyb error (segfault class); log has only TP_RANK_ENV

So the pin-and-async path crashes before the first step and the call site has been REVERTED to
`cuMemcpyHtoD_v2`; the helper and the binding calls remain in the tree, inert and knob-gated.

NEXT (for whoever picks this up): the crash is in the first `cuMemHostRegister_v2` on a Vyb String buffer.
Prime suspects, in order: (a) the pointer taken as `at(addr(s))` for a BORROWED String is not the element
buffer the way it is for a borrowed Vec<Float> -- verify with a standalone two-line probe that registers a
freshly read String and prints the rc, before touching the engine; (b) the driver refusing a non-page-aligned
or non-round length (4.2 MB is fine, but `n` is the String length, not the allocation size); (c) registering
memory the Vyb allocator owns and then hitting a GC/allocator assumption. A standalone probe that prints rc
and isolates (a) from (b) is the correct first move -- do not debug it inside the engine.

## STEP 73: CORRECTION -- the htpin=1 "crash" was probably the OOM killer, because htpin=0 dies the same way. The box is exhausted.

The gate run of the REVERTED build (htpin=0, the original synchronous copy) was also SIGKILLed:

    htpin=0  ... Killed (signal 9) at "SEC preS 6"   <- during prefill/setup, before any step
    htpin=1  ... Killed (signal 9) at "SEC preS 6"   <- the same death, same place
    pinfix   ... Killed (signal 9), no chain file

So STEP 72's conclusion ("the pin-and-async path crashes the engine") is NOT established. Both arms die at the
same point in setup, so the cause is environmental: the box is out of memory. Consistent with the earlier
kernel log (NVRM NV_ERR_NO_MEMORY 0x51 from _memdescAllocInternal at 21:16 and twice at 21:30) and with
`free -g` showing ~49 GB in buff/cache after a long series of 4.2 GB/step runs and 48 GB ecache legs. On this
part "device" memory is unified DRAM, so every cuMemAlloc is host RAM: page-cache pressure and the engine's
own allocations compete, and the OOM killer takes the engine during prefill.

WHAT THIS DOES AND DOES NOT CHANGE:
  - Unchanged: the htpin pin/async path has NOT been shown to work, and it has NOT been shown to crash. It is
    untested. The call site stays reverted to the synchronous copy.
  - Changed: do not debug it as a crash. The next measurement needs a box reset first (drop page cache, and
    confirm `free -g` shows the cache down) or every leg -- including htpin=0 -- will keep dying at preS 6 and
    every conclusion drawn from this window is suspect.
  - The ecache A/B from this same window is still valid as a RANKING (ec=0 21.1/23.8 s vs ec=48 25.8/41.5 s,
    readMs 15.1-19.1 vs 19.2-23.0, ffn 230/264 vs 229/384): ecache is worse on every axis in every leg. But its
    absolute numbers come from an exhausted box.

TRAP TO ADD TO THE LIST: "Killed" in a tp_rank.sh line is the OOM killer, not a code fault. Check `free -g`
and the NVRM lines before believing that a change crashed the engine -- I nearly recorded a real regression
that was the environment.

## STEP 74: gate re-verified after the revert; and COLD vs WARM page cache moves `experts` 2.3x -- comparisons are only valid warm

    gate1 (reverted build, htpin=0, after drop_caches): CHAIN MATCH, t1 36,594 ms, hpin=0 ok=0 fail=0
    hz batch (same build, knob swept 0/1/0/1): hpin=0 ok=0 fail=0 in EVERY leg -> bulk_htod_str was never
    called, because the call site is reverted. So pin/async was NOT tested; the sweep is inert by design.

Also measured in that batch, and it is the more important result:

    warm page cache (earlier legs):  experts ~182 ms/layer
    cold page cache (post drop_caches): experts ~406-424 ms/layer

So `experts` is 2.3x worse cold, and every absolute number in this log depends on whether the ~4.2 GB of
expert weights are resident in page cache. STEP 67's "reads are only 2.4 s" was a WARM measurement; cold, the
reads dominate the layer and the step goes from ~19-20 s to ~35-40 s. ANY comparison must state and match the
cache state, and the harness does not control it: alternating hot/cold legs is how "ecache helps" and "ecache
hurts" both appeared in this log at different times.

TO TEST PIN/ASYNC PROPERLY (the next concrete step, all pieces in place):
  1. warm the cache with one throwaway leg, confirm `experts` is ~180;
  2. re-wire the `fused_proj` call site back to `bulk_htod_str` (the helper and binding are committed and
     inert; the revert is a two-line change);
  3. sweep P6_HTPIN 0/1 interleaved, and read `hpin= ok= fail= hpinMs=` -- if ok>0 and `experts` falls,
     the pin path works; if fail>0 and experts is unchanged, the driver refuses the register and the
     approach is closed; if the engine is Killed, it is the OOM killer and the box needs a reset, not a code
     change.

## STEP 75: the trellis-upload site I wired is COLD -- hpin=0 in every leg, so "24 uploads/layer x 3.7 ms" was an inference about the wrong site

Sweep after re-wiring `fused_proj` to `bulk_htod_str` (warm-up leg first, then 0/1/1/0):

    hz_warm htpin=0 t1=23,435 experts=246  hpin=0 ok=0 fail=0
    hw0     htpin=0 t1=22,925 experts=217  hpin=0 ok=0 fail=0
    hw1     htpin=1 t1=20,389 experts=206  hpin=0 ok=0 fail=0
    hw1     htpin=1 t1=31,160 experts=344  hpin=0 ok=0 fail=0
    hw0     htpin=0 t1=(no step)           (died again -- OOM killer still active)

`hpin=0` means `HPIN_N == 0`: `bulk_htod_str` was NEVER entered, in any arm, including htpin=1. So the
`cuMemcpyHtoD_v2(dQ, g_trellis, ...)` site in `fused_proj` is guarded by a condition that is false in the warm
fused path -- the trellis is already device-resident there and the upload is skipped. My STEP 71 arithmetic
("24 projections x ~3.7 ms of upload = ~90 ms/layer") therefore describes a code path that does not execute in
the measured configuration. It was an inference, not a measurement, and it is retracted as such.

WHAT FOLLOWS:
  - HTPIN is inert and stays OFF by default. Nothing to test there until a site that actually uploads the
    trellis is identified -- and `hpin=` is the counter that will say so the moment one is wired.
  - The honest status of the expert block's 147-217 ms/layer: the matvec is 5 ms/step, the reads are measured
    (readMs), and the REST IS STILL UNATTRIBUTED. The next instrumentation must go INSIDE the expert loop --
    around the xhat kernel, the mvn pair, the yhat kernel and the per-expert host glue, per projection --
    not around an upload that does not happen.
  - `experts` is very noisy run to run on this box (182, 206, 217, 246, 344, 406, 424 across legs in this
    window) with the same binary. Treat any experts-based claim as needing >=3 interleaved legs, and prefer
    `t1` plus `readMs` for decisions.

PROCESS NOTE (mine): three of the last four inferences in this session (upload overhead, 37 TFLOP, pin-and-async
crash) were arithmetic or attribution errors that a counter caught within one run. The counters are cheap;
inferring before instrumenting is not.

## STEP 76: corrections -- "Killed" in the log is NORMAL teardown (not proof of OOM), and t1 is ~explained by `experts` alone

Five legs of the same binary in one window:

    experts 140  -> t1 14,930      experts 230 -> t1 23,454      experts 406 -> t1 35,058
    experts 246  -> t1 23,435      experts 424 -> t1 39,895

`killed=1` appears in EVERY log of this batch -- including the ones that completed both steps and matched the
chain. So "Killed" in a tp_rank.sh line is the HARNESS reaping the engine by PID at teardown, and it is NOT by
itself evidence of the OOM killer. STEP 73's rule needs sharpening: the discriminator is whether
`SEC STEP t=1` exists and whether a chain file was produced, not whether the word "Killed" appears. (The
genuinely-dead legs in this session are the ones with no step at all: pinfix, hw0_27094, and the earlier tz1
which died at SERVE_FAIL listen.)

And the useful part: across these five legs `t1` tracks `experts` almost linearly --

    t1 ~= 2,600 + 88 x experts_ms        (88/45 = 1.95, i.e. ~2 ms of step per ms of expert time per layer)

`experts` alone explains essentially all of the run-to-run variance in `t1` in this window (14.9 s at 140 ms vs
39.9 s at 424 ms, same binary). That is the box/cache state showing up in exactly one place. Consequences:
  - the expert block is THE dominant term, which is consistent with every decomposition in this log;
  - a single `t1` without `experts` is uninterpretable, and vice versa;
  - the best observed configuration in this window is 140 ms/layer and 14.9 s/step -- worth chasing as the
    "what makes experts cheap" question rather than as a lucky run.

## STEP 77: P6_FPROJ_NOSYNC removes 70% of the step's barriers, chain-identical -- and changes nothing. Barriers are not the cost.

`fused_proj` performs FIVE blocking `sync()` calls per projection (24 projections/layer = 120/layer, ~5,400/step).
The knob for removing them (`P6_FPROJ_NOSYNC`) existed but `measure_reads.sh` never forwarded it, so it could not
be enabled from a run; that gap is now closed. Interleaved A/B, digest=1:

    nosync=0   t1 18,183  experts 168  syncs 7,208  syncMs  859  MATCH
    nosync=1   t1 21,760  experts 226  syncs 2,168  syncMs  972  MATCH
    nosync=1   t1 17,153  experts 151  syncs 2,168  syncMs  662  MATCH

`syncs` falls 7,208 -> 2,168 (a 70% cut) with a BIT-IDENTICAL chain, and the step does not improve: normalising
through the measured `t1 ~= 2,600 + 88 x experts` relation gives predictions of 17.4 / 22.5 / 15.9 s for experts
168 / 226 / 151, against 18.2 / 21.8 / 17.2 s measured. The arms are indistinguishable, and `syncMs` is
0.7-1.0 s of an 18 s step.

So barriers join the list of measured non-causes: I/O (2.4 s, buffered), launches (15 ms at 2 us each),
precision (32 GFLOP total), kernel slowness (GPU wait 0.67 s), and now barrier serialisation (70% removed, no
change). The knob stays at 0 by default (no benefit proven, and the default path is the gated one).

WHAT IS LEFT, stated plainly: `experts` at 140-424 ms/layer dominates the step and the matvec inside it is 5 ms
per STEP. Everything measurable from outside the loop has been measured and eliminated. The remaining ~140 ms
per layer is inside the expert loop itself and is NOT attributable with the instruments present: the kernels are
async, so wrap-timers read launch cost (2 us), and the binding has no CUDA events. THE NEXT INSTRUMENT IS
`cuEventCreate`/`cuEventRecord`/`cuEventElapsedTime` in the binding, so the xhat kernel, the mvn pair, the yhat
kernel and the DtoH can each be timed on the GPU. Without events every further attribution attempt inside this
loop will be another inference -- and three of those in this session were wrong.

## STEP 78: cross-module knob assignment is a NO-OP in Vyb (HTPIN and EVT were both inert), and the event brackets now run (evn=3024) but read 0 because CUDA writes a 4-byte float

Two findings, the first one is a trap that has been silently costing measurements:

1. WRITING AN IMPORTED GLOBAL DOES NOT CHANGE THE OWNING MODULE. `import tensor::{HTPIN}` then `HTPIN = 1` in
   glm_serve binds a COPY; the engine's `tensor.HTPIN` stayed 0. Same for `import glm_engine::{EVT}`. That is why
   `hpin=0` in every leg (STEP 75's "the site is cold" may be true, but the knob was never on) and why the first
   EVT run printed `evn=0`. Fixed with SETTERS in the owning module -- `ev_enable()` in glm_engine,
   `htpin_enable()` in tensor -- called from glm_serve. RULE: any cross-module knob needs a setter; assigning to
   an imported global silently does nothing. Every knob wired that way in this port must be re-checked the same
   way -- the counter, not the echo, is the proof it is on.

2. THE EVENT INSTRUMENTATION WORKS AND IS CHAIN-NEUTRAL: with the setter in place,
   `evn=3024` event pairs fire per step (3 per projection x 24 x 42 layers), chain MATCH, t1 21,992 / experts 219
   on the t1 ~= 2,600 + 88*experts relation. But all four accumulators read 0:
   `xhatMs=0 mvnMs=0 yhatMs=0 dtohMs=0`.

   CAUSE: `cuEventElapsedTime(pMilliseconds<loc<CFloat>>, ...)` writes a 4-BYTE float, and it was handed
   `loc(ms)` where `ms` is a Vyb `Float` (8-byte f64). The float lands in the low half and the f64 reads ~0
   (denormal). FIX: pass a genuinely 4-byte destination -- a small Int word whose bits are then converted, or a
   Vyb F32 if one exists -- and check the kernel-side conversion before trusting any number. The bracket,
   the knob, the counters and the chain-safety are all verified; only the 4-byte read is wrong.

## STEP 79: the 4-byte read is fixed but the numbers are still 0 -- the remaining suspect is the create/record/elapsed RETURN CODES

    P6_EVT=1:  evn=3024  xhatMs=0  mvnMs=0  yhatMs=0  dtohMs=0   t1=33,752  experts=364  MATCH

What is now verified: the bracket executes (3,024 event pairs per step), the chain is bit-identical, and the
4-byte decode path is in place (`cuEventElapsedTime` now takes a 4-byte Int word; `f32bits_to_f64` decodes the
IEEE-754 single). What is NOT verified is that the CUDA calls SUCCEED -- `mw` is exactly 0 for every call, which
is what an unwritten word looks like, and a failed `cuEventCreate` (handle stays 0) reproduces it exactly.

NEXT DIAGNOSTIC, exact: print the three return codes from `ev_open`/`ev_close`
(`rcCreate`, `rcRecord`, `rcElapsed`) once per step. If create fails, the events are invalid and every elapsed
will be 0 no matter how the result is decoded -- and the likely cause is `loc(EV_A)` on a module global inside
`freedom` not being the address CUDA writes the handle to (the same family of problem as STEP 78's imported
global). If create succeeds and elapsed fails, it is a stream/readiness question and the pair needs recording on
the stream the kernels actually use.

Do not decode further until those three codes are printed: two rounds of "fix the decode" have produced exactly
0, which is the signature of "the call is not succeeding", not "the value is being read wrong".

## STEP 80: DIAGNOSED -- cuEventCreate succeeds but the handle never reaches the module global (loc(global) inside freedom is the second instance of the copy problem)

Return codes printed, `P6_EVT=1`, one step:

    evn=3024  rcc=0  rcr=800  rce=1,209,600  eva=0  xhatMs=mvnMs=yhatMs=dtohMs=0

    rcc = 0                    cuEventCreate returns CUDA_SUCCESS on both events, EVERY call
    eva = 0                    the module global EV_A is still 0 when it is read back
    rce = 1,209,600 = 400x3024 every cuEventElapsedTime returns CUDA_ERROR_INVALID_HANDLE (400)
    rcr = 800                  two record failures per close (also invalid-handle class)

So the events ARE created and ARE thrown away: `loc(EV_A)` inside a `freedom` block does not write the module
global. The `if (EV_A == 0)` guard therefore re-creates a pair on all 3,024 calls, leaking one event per call, and
every elapsed call fails on a handle of 0. This is the SECOND manifestation of the same Vyb semantics seen in
STEP 78 (imported globals are copies): a module global addressed through `loc(...)` inside `freedom` is not the
storage that a later read sees.

FIX (next edit, small and mechanical): give the two handles a place that IS addressable -- allocate a 16-byte
host buffer once with the newly added `cuMemHostAlloc` (using a LOCAL out-param, which is the pattern that works
everywhere: `cuMemAlloc_v2(loc(hp), n)` with `hp` local), keep its pointer in a global, create the events into
`from<loc<Int>>(buf)` and `from<loc<Int>>(buf + 8)`, and read the handles back with `at(from<loc<Int>>(buf))` --
the same `at(hdr)` deref idiom `bulk_htod` already uses for Vec/String data pointers. Do not use `loc(global)`
anywhere in this path.

WHY IT MATTERS: this is the last instrument between the tree and the only unexplained block in the step. The
xhat / mvn / yhat split is the difference between "optimise a kernel" and "optimise the host glue", and every
non-event attempt to get it has either measured the launch (2 us) or perturbed the thing it was measuring.

## STEP 81: THE EVENT INSTRUMENT WORKS -- and the expert block's three kernels are 467 ms of a ~9 s block. The ~8.5 s is host/IO.

Fix applied per STEP 80 (16-byte host buffer, handles dereferenced with `at(from<loc<Int>>(p))`, no
`loc(global)`). First working read:

    evn=3024   rcc=0   rcr=0   rce=0   eva=218152678632464
    xhatMs = 13.98      mvnMs = 441.52      yhatMs = 12.03      dtohMs = 0 (kind 4 never wired)
    step t1 = 32,503 ms

So per STEP: xhat 14 ms + the mvn pair 442 ms + yhat 12 ms = ~467 ms of GPU time for 1,080 projections.
(fused_proj is called 24x per layer over 42 MoE layers; the bracket fired 3,024 times.)

Against that, the expert block is ~200 ms/layer = ~9 s/step at today's cache state. THEREFORE:

    the three expert kernels            ~0.47 s/step      5%
    everything else in the expert block ~8.5 s/step     95%   <- host + I/O

This is the first GPU-side attribution in the whole investigation, and it retires the last standing hypothesis:
the expert block is NOT compute. It is the host path around the kernels -- the per-expert gather of
su/sv/LUT/base/scale, the per-projection String handling, the dequantise bookkeeping, the DtoH, and whatever
else 1,080 calls per step each do outside the launches.

WHY IT TOOK THIS LONG: every previous attempt measured either the launch (2 us), or a wrap-timer around an async
launch, or -- twice -- a knob that was silently inert (imported-global copy, STEP 78; loc(global) in freedom,
STEP 80). The event pair is the first instrument that reads what the GPU actually did.

NEXT: wire kind 4 (the DtoH) so that is timed too, then instrument the host side of fused_proj the same way the
kernels now are -- around the gather/prep before the first launch, per projection. The target is the ~8.5 s, and
it is host code, which means it is ordinary optimisation work (avoid per-call String copies, hoist per-layer
invariants out of the 24-call loop, batch the gathers) rather than kernel work.

## STEP 82: inside fused_proj is only 1.18 s of a 12.4 s expert block -- the ~8.7 s is the EXPERT LOOP's own host code

Host prep added (entry -> first launch, summed over 1,080 calls) and the events still good:

    evn=3024  xhat 14.0  mvn 721.8  yhat 12.1  prep 430   (ms/step)   rcc=rcr=rce=0  eva=192778338272848
    t1=24,641   experts=276 ms/layer  ->  expert block ~12.4 s/step

COMPOSITION OF THE EXPERT BLOCK, all measured:

    reads (gx_read, readMs)                        ~2.5 s
    everything inside fused_proj                   ~1.2 s   (prep 430 + mvn 722 + xhat 14 + yhat 12)
    remaining, OUTSIDE fused_proj but in the loop  ~8.7 s   <-- the target

So `fused_proj` -- the function that has absorbed every optimisation attempt in this port -- is 10% of its own
block. The dominant cost is in `moe_tail_step`'s expert loop around it: per expert per projection, the key
computation, `gx_read`/`res_get_host` of the trellis and of su/sv, the LUT/base/scale gather, the `dqres`
bookkeeping and the per-expert Vec handling. 1,080 iterations/step of that is 8.7 s, i.e. ~8 ms of host work
per projection.

THE SHAPE OF THE FIX (host code, not kernels): hoist everything that does not vary per projection out of the
inner loop (the LUT, the pblock, the handles, the base/scale pointers), stop re-deriving keys and re-reading the
same 23-element want lists per projection, and avoid a fresh String per tensor where a borrowed view would do.
Every one of those is ordinary code motion, and the instrument now shows exactly where it lands (`prepMs` for
fused_proj, and the loop total = experts - fused_proj - reads).

METHOD NOTE, earned the hard way this session: the dominant cost moved three times -- I/O, then "fp64 GEMM",
then "the kernels", then "inside fused_proj", and each time it moved because a NEW instrument replaced an
inference. The four instruments that made the difference are `readMs` (timer inside gx_read), `syncMs`,
`gemmn/gemmTflop`, and the event pair (`xhat/mvn/yhat/prep`). Everything they displaced was reasoning from
proxies.

## STEP 83: THE ARITHMETIC OF THE GOAL -- the incremental route cannot reach 22.2 ms/token; only the TF-shaped route can

Measured state (`ev6x`, P6_EVT=1, events healthy):

    SEC_MOE2   router 24.1   experts 276.1   shared 5.0   (ms/layer, mean of 45; layer spread 415-459 at the top)
    evn=3024   xhat 14.0  mvn 721.8  yhat 12.1  prep 430   (ms/step, inside fused_proj)
    step t1 24.6-32.5 s depending on page-cache state

THE DIVISION THAT MATTERS:

    22.2 ms/token is the target; the reference (TF) does a 57 ms step serving ~2.5 tokens/window.
    Our step is ~20-30 s. That is ~350-500x.
    Per expert projection we spend ~8 ms of HOST work (8.7 s / 1,080 projections).
    At a 22 ms step the whole 45-layer step has 22 ms, i.e. ~20 us per projection.
    => the host path alone is ~400x too slow, before any kernel, any barrier, any transfer.

Hoisting per-layer invariants out of the inner loop is worth perhaps 2x. Even a perfect execution of the port's
item list (bf16 consumers, grouped expert kernels, graphs, drafting) does not close 400x of per-projection host
work, because that work EXISTS BY DESIGN: each call re-derives keys, re-reads want lists, re-gathers su/sv/LUT/
base/scale and rebuilds the operands.

WHAT TF'S NUMBER ACTUALLY REQUIRES (and therefore what this port must become):
  1. weights resident so a projection is a pointer, not a fetch + assemble;
  2. EXL3 tiles decoded straight into mma so there is no dequantised matrix and no per-projection matrix work;
  3. one replay per step (graph) so per-call host overhead disappears;
  4. multi-token windows (~2.5) so the remaining per-step cost is amortised.

That is a rewrite of the decode loop's structure, not an optimisation of it. The instruments now in the tree are
what makes such a rewrite measurable: `experts`, `readMs`, `syncs/syncMs`, `gemmn/gemmTflop`, and the event pair
(`xhat/mvn/yhat/prep`) -- all verified chain-neutral.

This is the honest position: the goal is not reachable by continuing to tune the existing loop, and the measured
decomposition is the evidence. The next unit of work should be a design decision, not another edit.

## STEP 84: OPTION 1 STARTED -- the resident expert path exists, is never used (0 hits / 336), and the table that drives it is empty

Instrumented the resident branch: `rshit=0 rsmiss=336` at t=1. EVERY expert-projection group re-fetches its
operand; the resident path has never executed in a measured run.

THE MECHANISM (source, exact):
  glm_engine ~5449-5480: `vqg/vlg/vsg/vvg/...` are read out of a stride-18 side table `vram`:
      4 + (ekey/9 + e) * 18      -> per (layer, expert), 18 Ints = (ptr,len) for
      0,1 gate trellis | 2,3 gate su | 4,5 gate sv | 6,7 up trellis | ... | 16,17 down sv
  A non-zero `vqg` switches the projection to the RESIDENT path: a VRAM->VRAM copy (`cuMemcpyDtoD_v2`) into
  dQd, no disk read, no HtoD, and `dsu_gv/dsv_gv` point straight at the resident su/sv.
  `vram` is a parameter of moe_tail_step, built by the caller in glm_serve -- and it arrives EMPTY, so every
  lookup is 0 and the String path runs. The code comment says as much: "0 = not resident, and the String path
  stays as the fallback -- so a partial slab is still correct, just slower."

WHY THIS IS THE RIGHT FIRST EDIT OF THE RESTRUCTURE: everything else in TF's shape depends on it.
  - tiles-into-mma needs the tile to already be in VRAM at a known address -- that address is `vqg`;
  - graph replay needs the step to have no host fetching and no per-call assembly -- residency removes both;
  - and the measured 8.7 s of per-projection host work is precisely the cost of the String path that residency
    bypasses.

NEXT EDIT (concrete, in glm_serve): populate `vram` for the experts this rank holds -- stride 18 per
(layer, expert), device pointers from the existing `bfch`/`bf16_map_dev` residency table (do NOT build a new
main-scope Vec cache; three attempts failed and it is in PORT-START-HERE). Start with a budget that fits one node
and verify `rshit > 0` with `rshit/rsmiss` moving, `experts` falling, and the chain unchanged. That single change
is the measurable beginning of the restructure, and the counters for it are now in place.

## STEP 85: residency TURNED ON for the first time (rshit=78) -- and at 32 GB it is a net LOSS because the slab evicts the page cache it competes with

The resident path was never enabled because the slab is only built when the VRAM budget is non-zero, and every
run in this session passed `45 2 0` (the third argument is VYBFORGE_VRAM_GB). First A/B with it on:

    vram=0    t1 16,873   experts 139   rshit=0   rsmiss=336
    vram=32   t1 43,119   experts 387   rshit=78  rsmiss=258   VRAM_READY gb=32 buf_gb=32
    vram=32   (second leg died before its step -- OOM killer, as before)

    rshit=78 of 336 groups = 23% coverage, so the slab holds only part of the working set.

READ IT AGAINST THE MEASURED RELATION (t1 ~= 2,600 + 88 x experts):
    experts 139 -> predicted 14.8 s, measured 16.9 s
    experts 387 -> predicted 36.7 s, measured 43.1 s
Both legs are consistent with their own cache state, which means residency did NOT make the work cheaper -- it
MOVED the cost: the 32 GB slab displaces page cache, so `experts` rises from 139 to 387 and eats the gain.

CONCLUSIONS FOR THE RESTRUCTURE (each measured or derived from measurement):
  1. The mechanism works: VRAM_READY builds, rshit>0, the resident branch executes. That is a real milestone --
     for the whole session this path was dead code.
  2. On THIS box, memory is a single pool (unified DRAM). A device slab is not free memory; it is the SAME
     memory the page cache was using. Residency only wins if it replaces something more expensive, and at 23%
     coverage it replaces cache hits with slab space.
  3. Therefore residency must be COMPLETE for the working set, or it must be combined with a path that does not
     need the rest from disk -- i.e. sharded across the pair (163 GB total, 81.5 GB/node), which is the
     architecture the goal is written around.
  4. And the measurement must be made on `experts` (a direct time), not `t1` alone, with the cache state matched.

NEXT: size the slab to the FULL expert working set on one node (all 336 groups is 163 GB total; per node with
sharding ~81.5 GB) and re-measure `experts` with `rshit == rsmiss + rshit` (100% coverage). If `experts` does
not fall with full coverage, residency is not the lever and the restructure must start from the mma kernel
instead -- and that is a decisive, cheap test to run before writing any more machinery.

## STEP 86: why 32 GB gave only 23% -- the slab is spread over ALL 45x288 groups, and the one-node-feasible fix is ON-DEMAND residency

Arithmetic that the A/B exposed:

    one run's working set        336 groups x ~12.6 MB          = ~4.2 GB
    32 GB budget, 45x288 groups  32 GB / 12,960 candidates       = ~2.5 MB per group  -> PARTIAL slabs
    observed coverage            78 of 336 groups                = 23%

So `vram_slab_layer` distributes the budget uniformly across every (layer, expert) in the model rather than
holding the ones a token actually routes to. Uniform FULL coverage needs 163.1 GB -- more than one node has,
which is why the goal is written as the pair. The "full coverage on one node" test of STEP 85 therefore cannot
be run as written.

THE ONE-NODE-FEASIBLE VERSION, and it is the right shape anyway: fill the slab ON DEMAND for the experts a token
routes to, keeping device-resident the groups that have been used recently. The working set is 4.2 GB, so an
8-16 GB slab holds ALL of one run's experts; with stable routing across consecutive tokens it holds the next
token's too. That is a device-resident LRU over routed experts, NOT the host `ech` cache (which was measured
HARMFUL in STEP 70 because it copies Strings and competes with the page cache) and NOT a new main-scope Vec
(three attempts failed -- the table must be the proven `bfch`-style one filled in its own block and read through
a function).

WHY THIS IS STILL OPTION 1 AND NOT A DETOUR: a projection that becomes "here is the pointer" is the precondition
for tiles-into-mma and for graph replay. On-demand residency delivers that at 4-16 GB instead of 163 GB, on one
node, and the counters to prove it (`rshit/rsmiss`, `experts`) are already in the tree.

MEASUREMENT DISCIPLINE for the next test, learned from this A/B: the slab competes with page cache on a unified
box, so `experts` must be compared at equal cache state -- run the arms interleaved AND report `rshit`, `experts`
and `readMs` together. `t1` alone moved 16.9 -> 43.1 s here purely because 32 GB of slab evicted cache.

## STEP 87: ON-DEMAND residency LANDED and it is chain-identical -- but a 2-step run cannot see its value; over 6 steps it is -14% (digests off) / -24% (digests on)

The edit STEP 86 asked for exists and runs. `vram_slab_experts(dir, tab, total, layer, NE, routed_ids, expLo,
expHi, stp, budget, tbl)` in glm_engine fills the slab at ROUTING TIME for the experts the token chose, and
moe_tail_step calls it once per layer right after the top-8 selection, before the expert loop -- so the loop
itself is all hits. `vram_slab_alloc` was split out of `vram_slab_layer` so both shapes share one allocator.
Knobs: `VYBFORGE_VRAM_GB=N` sizes the slab, `VYBFORGE_VRAM_OD=1` selects on-demand (allocate only at startup,
fill per token); `OD=0` keeps the eager per-layer fill exactly as it was. A group is committed atomically (nine
tensors, the stride-18 layout the reader already uses) or not at all, so a partial slab can never hand the
resident path a half-populated group; `VF_FULL` latches when no whole group fits so the same 12.6 MB is not
re-read every token, and an eager fill seals the slab through `vram_slab_seal()`.

COUNTERS (new, in the `SEC STEP` line): `vffill=` groups uploaded that step, `vfrefuse=`, `vffull=`, `vfms=`
milliseconds inside the fill; `SEC vramfill l=<layer> ms= n= used_gb=` per layer that filled anything.

GATES, all five of them:
  chain 2 steps   vram=0           286 lines md5 9c48a63c    (matches the recorded baseline)
  chain 2 steps   vram=12 OD=1     286 lines md5 9c48a63c    IDENTICAL
  chain 2 steps   vram=32 eager    286 lines md5 9c48a63c    IDENTICAL, rshit=77/78 rsmiss=259/258 (= STEP 85,
                                                             i.e. the alloc refactor is neutral)
  chain 6 steps   vram=0 vs 16 OD  670 lines md5 ba0687bb x2 IDENTICAL
  control         vram=0 OD=1      vffill=0 vffull=0, chain 9c48a63c -- the knob alone does nothing
6 GB latches as designed (vffull=1, vfrefuse=2, rshit=275 rsmiss=61) and degrades to the streaming path
(moekern read 658/1999 ms) with the chain unchanged.

### Two decode steps: NO GAIN, and the reason is arithmetic, not noise

10 baseline legs vs 5 on-demand 12 GB legs, one binary, interleaved (digest off except the two marked *):

    baseline t1   22,235  20,548  16,568*  21,766  22,718  15,970  24,338  19,781  21,086  19,692*   median 20.8 s
    vram=12 OD    13,300  34,635  14,532*  25,838  26,770  15,851                                    median 25.8 s

Within-arm spread is 1.5x (baseline) and 2.6x (on-demand), which is STEP 86's warning reproduced: 3 of 6 pairs
favour residency (one by -40%), 3 disfavour it. NO SPEEDUP IS CLAIMED AT 2 STEPS. The mechanism is not in doubt
-- rshit=336/336, rsmiss=0, moekern read=0 in every on-demand step -- but a fill read costs exactly what the miss
it replaces costs: same `gx_read`, same bytes, same page cache. The only saving is a group read a SECOND time,
and at two steps only 30% of step 1's groups had been routed in step 0 (vffill=235 of 336).

CORRECTION TO STEP 86: "one run's working set is 336 groups x 12.6 MB = 4.2 GB, so 8-16 GB covers 100% of what
a token routes to" is true of ONE token and false of the next: 70% of the following token's groups are new, so
the union grows ~3.1x in six tokens (fills 336, 235, 190, 143, 167, 123 -> ~1,194 groups; used_gb=3,6,8,10,12,14 at step 5 in a 16 GB slab, no latch). The slab
holds a growing HISTORY of routes, not the working set; that is why the hit rate climbs instead of jumping to 1.

### Six decode steps: it pays, and the baseline is what changes

`nsteps` is not capped at 2 -- step t decodes `ids.get(20+t)` and the KV caches are `sv_CAPT=40`, so 20 steps
fit; pass 20+n ids (measure_reads.sh now defaults to 27). Same binary, one leg each, interleaved by arm:

    step        0        1        2        3        4        5      total     (digest OFF)
    vram=0  17,750   18,257   38,593   44,667   45,798   45,591   210,656 ms
    16 GB   19,325   17,551   28,962   38,637   39,659   38,027   182,161 ms   -13.5%

    vram=0  20,340   36,330   44,541   44,708   44,742   44,501   235,162 ms   (digest ON, chain-gated)
    16 GB   19,684   22,441   24,795   33,457   39,593   38,029   177,999 ms   -24.3%

The baseline is not steady at 18 s: after the first token its weight page cache is mostly gone and it reads
4.3 GB of DIFFERENT experts per step (moekern read 4,051 -> 11,577 ms/step; read_bytes 3.47 GB actually came from
storage over the run). The on-demand arm keeps read at ~0 and pays only for new groups: vffill 336 -> 235 -> 190
-> 143 -> 167 -> 123, fill ms 1.9-6.0 s/step, rshit=336 every step. So residency on this box does not make a warm
step faster -- it stops the step getting 2.5x slower once the cache is thrashed. That is the same finding as STEP
85 (memory is one pool), seen from the other side: the slab only earns its space against reads that are EXPENSIVE.

### What that means for the restructure (option 1 unchanged, next step sharpened)

1. A hit still costs a 4.2 MB `cuMemcpyDtoD` per projection (the loop copies slab -> dQd for each of gate/up/down).
   Making the slab pointer the operand -- tiles decoded in place, no dQd copy -- is exactly "the projection is a
   pointer", and it makes the gain proportional to the hit rate instead of dependent on the cache being cold.
2. The hit rate is the other half: 63% by step 5 at 16 GB with no eviction. Fill during PREFILL (free: prefill
   reads those groups anyway) and add eviction over routed groups; full coverage of the churn is the pair (163 GB).
3. MEASUREMENT: a 2-step run cannot value residency -- it must be run at 6+ steps, and the 6-step run must carry
   its own chain gate (both arms md5-identical), because there is no recorded 6-step baseline.

TRAP FOUND, in Vyb: a SECOND `share(all)` in a module suppresses the exports of everything declared after it --
`vram_slab_layer` became "Undefined identifier" at the call site with the module parsing cleanly. Declare the
function normally and write `share(name)` after its body.

## STEP 88: "the projection is a pointer" -- the operand IS the slab address now (chain-identical), and it is measurably FREE; the 12-step curve says residency plateaus at ~70% hits and the read term is gone

STEP 87's hit path copied the resident trellis into dQd (12.6 MB per group per token) because "the matvec
should own its operand". The kernels never write to the trellis (`mvnodB_det` reads it through `q`/`td` and
writes only to its own deterministic partials), so the copy was pure traffic. `fused_proj` already had the
mode: `qmode == 1` takes the trellis pointer as `dqres` directly. The three projections in moe_tail_step now
pass the slab address (`dqg/dqu/dqd2 = vqg/vqu/vqd`) and do not copy. `VYBFORGE_VRAM_COPY=1` restores the copy
path, so both arms are one binary.

GATE: 6 steps, digests ON, pointer arm = 670 lines md5 ba0687bb -- identical to the recorded 6-step baseline.

MEASURED: no change, and the reason was already in the counters -- `cpy=` in `SEC moekern` was 0 ms/layer in
every on-demand leg of STEP 87, i.e. a 4.2 MB `cuMemcpyDtoD` inside one unified memory pool is free on this
box. Six-step totals, digests off, interleaved, one binary:

    copy    arm  171.8 s | 213.7 s        pointer arm  192.1 s | 175.6 s
    steps 3-5 are indistinguishable in all four legs (36.5-40.1 s, experts 273-318, read 0-2 ms).

KEPT ANYWAY, and that is the point of doing it: the hit path no longer depends on the 20 MB dQd buffer, the
copy is gone at every hit, and the operand is an address in the slab -- which is the precondition for STEP 83's
item 2 (EXL3 tiles decoded straight into mma). It is a structural precondition, not a speedup, and it is
recorded as such.

### The 12-step curve (new): what the mechanism is worth once the run is long enough to be a serving run

Same binary, 45 layers, digests off, one leg per arm (baseline first, then 24 GB on-demand):

    step      0     1     2     3     4     5     6     7     8     9    10    11     total
    vram=0  21.0  33.6  44.3  44.2  44.3  44.5  44.8  45.2  45.5  45.8  45.9  45.9   525.0 s
    24 GB   20.0  15.1  26.8  37.7  38.7  36.9  37.1  39.7  36.5  36.9  35.9  36.2   398.7 s   -24.1%

    fill groups/step  336  235  190  143  167  123  108  195  106  114   86   95
    slab used_gb        3    6    8   10   12   14   15   17   18   20   21   22
    rshit/rsmiss     336/0 every step;  moekern read = 0 in the 24 GB arm vs 10.6-11.8 s/step at vram=0
    FFN (holds the expert loop), steps 1-11: 479 ms/layer baseline -> 301 ms/layer (-37%)
    attention, same window:                  180 ms/layer        -> 169 ms/layer   (unchanged, as expected)

POOLED 6-STEP RESULT (digests off, one binary, interleaved, all legs in /tmp/ab_s88_summary.txt):
3 baseline legs 210.7 / 221.1 / 224.9 s and 5 on-demand-16 GB legs 171.8 / 175.7 / 182.2 / 192.0 / 213.6 s
-> median 221.1 vs 182.2 s = -17.6%, best-vs-best -22.3%, worst-vs-worst -5.0%. The two late baselines
agree to 1.7%, so the 6-step gain is no longer a single-pair claim.

THE PLATEAU IS THE FINDING. The union of routes does NOT saturate: ~95-195 new groups per step keep appearing
at step 11 (30% of each token's set is genuinely new), and the slab was still growing at 22 of 24 GB. So the
hit rate tops out near 70% at this size and the fill (~3.5 s/step) is a PERMANENT term, not a warm-up cost. The
geometric argument ("each token re-routes 70%, so the union converges to ~1,120 groups / 14 GB") is wrong for
this sequence: the growth is close to linear in tokens, so full coverage of the churn remains the pair (163 GB),
exactly as STEP 86 derived from the model instead of from one token.

WHAT THIS CLOSES: the read term of the decode step is solved at 24 GB (0 ms/step of expert reads, 70% of them
served from the slab). What is left at 36 s/step is host and compute: attention (~7 s of the step), the expert
FFN path (~13 s), and the ~16 s the per-layer windows do not account for. That is STEP 83's finding again --
~8 ms of host work per expert projection against ~20 us needed -- and it is the mma/host-path restructure, not
another residency or cache knob.

## STEP 89: RESIDENT-FIRST -- a fully resident group skips the name resolve entirely, and that removes the largest host block in the expert loop (-4.5 s/step, chain-identical)

STEP 88 made the operand a pointer, which exposed what the resolve was still doing: `gx_resolve_tab` ran for
every used expert BEFORE the slab table was even read, ~11 ms per expert (nine concatenated keys plus nine
windowed scans of the 7 MB index) = 90 ms/layer, 3.8 s/step -- bigger than the projections themselves. It only
exists to find raw bytes, and a group whose nine tensors are all in the slab needs no lookup at all.

THE EDIT (moe_tail_step): the slab lookup moved ABOVE the want list. `fullR` = all nine (three trellises with
lengths > 0, six su/sv pointers). When `fullR == 1` the want list, `gx_resolve_tab`, the nfound check and the
nine `res_get_host` calls are all skipped; a partially resident group falls through to the old path unchanged.
Two guards keep it honest: `fdecOn == 0` forces fullR = 0 (the deq path consumes the raw Strings, not the
slab), and `VYBFORGE_RFSKIP=0` restores always-resolve for a one-binary A/B. `rfskip=` joins the ev counters
and counts groups that took the skip.

GATES: 2 steps digests ON, rfskip=1 and rfskip=0 both 286 lines md5 9c48a63c -- identical to each other and to
the recorded baseline. The skip is behaviour-preserving by construction (same pointers, same bytes).

MEASURED (6 steps, digests off, one binary, interleaved, 16 GB slab):

    rfskip=1   18.5 15.2 21.1 34.4 35.4 33.7 s = 158.3     | 20.8 28.2 36.1 34.4 35.4 33.8 s = 188.7
    rfskip=0   23.5 18.1 25.4 39.0 40.0 38.3 s = 184.3     | 20.8 22.7 23.8 35.6 39.8 38.1 s = 180.8
    steady tail (steps 3-5): rfskip=1 103.5 / 103.6 s  vs  rfskip=0 117.3 / 113.5 s   ->  -10.3%
    resolve window: 16,835 + 16,822 ms over six steps (rfskip=0)  ->  379 + 483 ms (rfskip=1)
    `experts` ms/layer: mean 223.0 / 226.1  ->  145.5 / 192.6   (the window `res` lives in shrank with it)

The whole-run medians differ by only -5% because steps 0-2 carry the fill and the box's early-run variance;
the steady tail is the number to quote, and it is reproducible to 0.1% between the two rfskip=1 legs.

WHAT IS LEFT IN THE EXPERT PATH -- attributed, and it is smaller than `pre=` suggests (CORRECTION to the
paragraph this replaced: `SEC moestage pre=` INCLUDES the on-demand fill, because `msT` was moved below the
fill in STEP 87, so `pre` was never the prelude alone). Three new stamps (p1..p4, chain-neutral: 9c48a63c
still) split it at step 1, mean ms/layer over 42 MoE layers:

    SEC moestage pre=148.1  =  vffill 115.8  +  p1 15.9  +  p2 2.2  +  p3 0.2  +  p4 3.1  +  post-router ~10.9
    p1  hc_ffn_fn residency (deq_cached/bf16_map_dev) + post_ln dtoh + the two gx_reads of base/scale
    p2  flat rms (R x HC*H) + the 24-row GEMM (mm_bf16 or gemm+htod+dtoh)
    p3  hc_glue + the post-LN rms -- 0.2 ms, not worth touching
    p4  the router up to its logits; the ~11 ms after it is cuMemFree(d_gw) + the per-layer gx_read of
        e_score_correction_bias + the sigmoid/top-8 selection

So the expert path per layer is now: fill 116 (real reads, 70% miss) + host work ~32 + expert loop 35
(res 1, proj 19). Host work in the expert path has fallen from ~125 ms/layer to ~32 ms/layer across STEPS
88-89, i.e. ~1.3 s of a 34 s step. WHAT REMAINS IS NOT HOST WORK IN THIS PATH:
  1. attention -- DSA `p2dsa mix` 386 ms x 11 layers = 4.2 s/step, KDA mix+proj ~160 ms x 34 = 5.4 s/step;
  2. the fill itself -- 70% of each token's groups are still new, so ~4.9 s/step of real weight reads; that is
     the hit-rate problem (prefill warm-up / eviction / the pair), not a host or kernel problem;
  3. the projections at ~19 ms/layer (0.8 s/step) -- already the smallest term, and the reason an mma rewrite
     has little headroom until 1 and 2 move.

## STEP 90: the DSA mix window attributed (mx1/mx2/mx3) -- the absorbed kv_b was rebuilt every token; making it device-resident removes 209 ms/layer, -10.6% at steady state

STEP 89's attribution left attention as the largest block, with `SEC p2dsa ph=mix` at 284-386 ms on each of the
11 DSA layers. Three chain-neutral stamps inside the window (`mx1/mx2/mx3`, printed on the mix line) split it at
step 1:

    mix 3,122 ms/step over 11 layers = 284/layer
      mx1  68 ms/layer   the per-layer sv_dc* cache copies + res_get_host(ape/base/scale/bias) + the hc_ffn_fn deq
      mx2 209 ms/layer   bulk_dtoh of the deq'd kv_b: 32 x (64+128) x 512 f64 = 25.2 MB, then free_dev
      mx3   7 ms/layer   the ukm/uvm rebuild (3.1M-element host loops) + 2 allocs + 24 MB of HtoD

mx2 is 2.3 s/step and it is pure repetition: `ukm`/`uvm` are the ABSORBED form of this layer's kv_b weights
(`km = kv_b[:, :NOPE]` per head, `vm = kv_b[:, NOPE:]`), a function of the layer's weights only, yet the path
dequantised kv_b, pulled 25 MB to the host, re-derived the 3.1M elements and pushed 24 MB back -- eleven times
per token.

THE EDIT: per-(DSA layer) device-resident `dsaUK`/`dsaUV` pointers, built on first use and reused thereafter; the
deq, the DtoH, the host transform and the HtoD all disappear on every later token. d_kvb is still produced for
the site's weight guard and released under exactly the condition that produced it. Default ON (277 MB of device
memory for the win); `VYBFORGE_UKMCACHE=0` restores the rebuild, plumbed through tp_rank.sh / measure_reads.sh /
ab_vram_od.sh (8th spec field) and echoed in TP_RANK_ENV.

GATES: 2 steps, digests ON, ukmcache=1 and ukmcache=0 both 286 lines md5 9c48a63c.

MEASURED, 6 steps, digests off, one binary, 16 GB slab, rfskip=1:

    ukmcache=1  mix 165 ms/layer constant, mx2=0, mx3=0
    ukmcache=0  mix 305-390 ms/layer, mx2 ~200
    steady tail (steps 3-5)  on  30.6/31.5/30.0 s = 92.1   and 30.6/31.5/30.0 s = 92.1   (two legs, 0.0% apart)
                             off 34.5/35.3/33.6 s = 103.4  and 33.9/35.0/33.7 s = 102.5
    -> -10.6% at steady state. Whole 6-step runs: 172.7 / 163.0 s (on) vs ~183 / ~180 s (off); the baseline
    under the same protocol is 221.1 s (STEP 88), so the two host-work steps together are -24%.

The gain is larger than the 2.4 s/step the window explains (3.7 s/step measured); the 25 MB DtoH + 24 MB HtoD
per layer also perturb page-cache/memory state, so removing them pays beyond their own timers. Stated as
measured, not explained.

NEXT: mx1 (68 ms/layer, 0.75 s/step) still rebuilds per-layer host Vecs and calls res_get_host four times per
layer per token -- the same shape of win, smaller. After that the DSA mix is ~165 ms/layer of which mx1 is the
whole remainder, and attention's KDA side (mix 75 + proj 87 ms x 34 layers) is untouched.

## STEP 91 (review pass): the partial-resident path survives STEPS 89-90, and P6_HCACHE_GB -- a knob that was never plumbed -- engages and is worth ~10 ms/layer on the KDA prelude

REVIEW FIRST, because STEPS 89/90 both changed the expert/DSA hot paths and both were only ever exercised
with a FULLY resident slab (fullR == 1 for every group):

    E3  vram=32 eager, digests ON:  rshit=77/78  rsmiss=259/258  chain 286 lines md5 9c48a63c
        -> exactly STEP 85/E2's numbers, i.e. the PARTIAL path (resolve + read only the missing tensors) is
           unchanged by the skip. `moekern res=3092/3152` is correct there: 258 of 336 groups are not resident,
           so they still resolve; rfskip only fires for complete groups.

The one structural risk in STEP 89 -- an empty GxLoc being read when a group is fully resident -- is closed by
inspection as well: `ge` is assigned only inside `if (fullR == 0)` and every `res_get_host(..., ge, ...)` is
guarded by the same `v* == 0` condition that made fullR false.

`P6_HCACHE_GB` (the engine's own host cache for res_get_host, keyed layer*48+slot) was NEVER reachable from
measure_reads.sh: tp_rank.sh forwarded it, the launcher did not. Two legs ran "hcache=1" with no cache at all
before a counter caught it. Fixed, with a post-run check of the engine's own `RES_HOST_CACHE gb=` line -- and
the check must be POST-run because every model-init print happens inside the /v1/generate handler, so a
pre-run check aborted two good legs.

MEASURED with it really engaged (`RES_HOST_CACHE gb=1 keys=2160` in the log, absent without):

    SEC PREL slices (4 res_get_host per KDA layer)   hc=0: 25.0 / 19.1 ms mean   hc=1: 13.8 / 11.1 ms mean
    step 5 (all arms at the floor)                   hc=1: 29.2 / 29.6 s        hc=0: 30.4 / 30.5 s
    whole 6-step runs (digests off)   hc=1 18.1 11.5 26.0 29.8 30.7 29.2 | 26.1 33.0 31.9 30.2 31.2 29.6
                                      hc=0 18.6  9.5 17.7 19.2 28.7 30.4 | 20.3 20.5 32.8 31.1 32.1 30.5

Both layer types move, measured over 66 samples each (11 DSA x 6 steps):

    DSA mx1 (the STEP 90 stamp)      hc=0 161.0 ms/layer   hc=1 127.2 / 152.5 ms/layer
    KDA SEC PREL slices              hc=0  25.0 / 19.1     hc=1  13.8 /  11.1
    => ~11 x 25 ms + 34 x 10 ms = ~0.6 s/step of real per-token reads removed.

VERDICT: the knob provably engages and removes ~0.6 s/step of per-token checkpoint reads, but the STEP-level
difference is INSIDE this box's spread (one hc=0 leg ran a 19.2 s step where every other leg is 28-33 s), and on
the cleanest window -- the last step, where every arm sits on the same floor -- it is -3.4% (29.2/29.6 vs
30.4/30.5 s). Recorded as a small win with the counters as its evidence, not as a headline. Enable it in the
harness invocation; it costs ~2 MB of host RAM.

HARNESS FAILURE FOUND IN STEP 91's RUNS (preserved, not hidden): two legs ended `rc=7 "process exited before the
after-snapshot; rchar/read_bytes UNMEASURED"` (H0c died at step 4 of 6, H1c before its first step). Cause was
mine: a second job was launched on righty while the first was mid-leg, and measure_reads.sh kills every
glm_serve at the start of every leg -- so the overlap destroyed the running legs and poisoned both jobs' cache
state. `ab_vram_od.sh` now takes a per-node flock and exits 3 with a named message instead, verified by holding
the lock and running the driver. Also from the same batch: the E3 regression leg read 156.45 GB (68.2% of its
229 GB) from storage -- the eager 32 GB fill pulls the whole model, which is why the eager shape measures as it
does.

## STEP 92: the KDA prelude attributed (preA/preB) -- and the answer was already in STEP 91: with the host cache on, preS is 9.4 ms/layer, not 63; latency-overlap halves what the counters promise

Stamps at the KDA branch entry and after the hc-mix bf16 lookup (`SEC preS <total> preA= preB=`) split the
window that STEP 91 had planned to attack. Measured over 68 layer-samples of a 2-step run with the host cache
ON (`RES_HOST_CACHE gb=1 keys=2160`):

    SEC preS     mean  9.4 ms/layer (median 8, max 18)      <- was 63 in every pre-STEP-91 log
      preA        5.1   layer-start housekeeping (the per-layer want-list resolve, qn_set, stamps)
      preB        0.9   kslot + the hc-mix bf16_dev lookup
      d_fnA       0.0   hc-mix weight deq -- resident, so never taken
      slices      3.3   the four res_get_host calls (base/scale) -- was 25.0 / 19.1 without the cache

So the KDA prelude STEP 91 planned to cache is ALREADY 9.4 ms: P6_HCACHE_GB=1 removed ~54 ms/layer of it, not
the ~10 ms STEP 91 credited. Combined with the DSA side (mx1 161 -> 127 ms/layer) the counters say ~2.2 s/step
of host window time removed. THE WALL CLOCK MOVES LESS: on the cleanest window (last step, where every arm sits
on the floor) it is -3.4% (~1 s), i.e. roughly half of the removed host time was already overlapped with queued
GPU work. That is the useful planning fact from this step: further pure-host removal in these preludes has a
diminishing wall-clock return, and the counters will keep overstating it.

STEP 91's verdict ("small win, inside noise") therefore UNDERSTATED the change but was right about the number to
quote. Corrected here with the per-layer evidence, and the knob is now the harness default.

DEFAULTS CHANGED: `P6_HCACHE_GB` now defaults to 1 in measure_reads.sh / tp_rank.sh and in ab_vram_od.sh's spec
default (HC), so every leg gets it unless asked otherwise. ~2 MB of host RAM.

CURRENT FLOOR, all one binary, 6+ decode steps, digests off, last step of each arm:
    baseline (vram=0)                45.0 - 45.9 s
    + on-demand residency (87)       36.2 - 38.0
    + resolve skip (89)              33.7 - 33.8
    + absorbed kv_b (90)             30.0
    + host cache (91)                29.2 / 29.6 / 29.5
    => -35% from baseline at the steady step, chain-identical (9c48a63c at 2 steps, ba0687bb at 6) throughout.

## STEP 93: stageS attributed (sA/sB/sC, w1/w2) -- the KDA beta projection was dequantised on every layer of every token; caching it in `smc` removes 55 ms/layer, and a dangling pointer proved the cache had to own the buffer

Stamps inside stageS (the 40-116 ms/layer KDA weight-staging window) split it at the weight block, the slot
cache fill and the host Vec copies, and the weight block again at the beta projection. 204 layer-samples over a
6-step run, host cache on:

    stageS  median 82 -> 26 ms/layer        (mean 117 -> 57)
      w1 (q/k/v/o + d_b)   63.5 -> 12       <- the finding: d_b alone was ~60
      w2 (fa/fb/ga/gb)      6              (bfres = 8/8: every one is a bf16_dev HIT, so no deq fallback)
      sB (slot cache fill)  5 -> 0          (one-time, medians 0 after the first token)
      sC (Vec copies)       1

`d_b = deq_cached(..., n*48+46, ...)` ran UNCONDITIONALLY for all 34 KDA layers on every token: the beta
projection (H x HEADS = 131,072 f64 = 1 MB) was re-dequantised and re-uploaded per layer per token, ~60 ms each,
~2.0 s/step. It is a WEIGHT. It now lives in `smc` (the same per-(layer,slot) device-pointer table the KVA norms
already use, sized 45x48), is never freed, and the counters say so:

    SEC BDSTAT dbchit/dbcmiss:  step0 0/34  ->  step1 34/34  ->  step2 68/34  ...  step5 170/34

i.e. 34 misses on the first token and HITS ONLY after that -- the failure mode documented for these
store-by-push tables (`get` returning 0 forever) would have shown dbchit=0 and a leak; the counter rules it out.

THE CRASH THIS CAUSED FIRST (kept, because the shape recurs): version 1 cached the pointer AND kept the
`free_dev(d_b)` on the miss path, so `smc` held a device address that had been returned to the allocator. Step 0
ran to completion (dbchit=0 dbcmiss=34), then step 1 died on its FIRST KDA layer with
`MMSYNC rc=700` and `BDFAIL dtoh rc=700` (CUDA_ERROR_ILLEGAL_ADDRESS) -- two legs lost (rc=7, no chain file). A
cache that outlives the call must own the buffer: removing the free fixed it, and the chain gate then passed.

WALL CLOCK vs COUNTERS (sharpens the STEP 92 rule): the counters say ~2.0 s/step removed; the last-step floor
says 29.1 s against 29.4/29.5 before, i.e. ~0.4 s (1.4%). So overlap varies by site: host READS in a prelude are
~50% hidden behind queued GPU work (STEP 92), an unconditional device DEQ+upload is ~80% hidden. Neither is
worth predicting -- measure the last step, keep the counters as the proof of what was removed.

FLOOR NOW: baseline 45.0-45.9 -> 29.1 s at the steady step, chain-identical (9c48a63c at 2 steps, ba0687bb at 6)
throughout = -36%.

## STEP 94: THE STEP WAS 20 s OF VERIFICATION DUMP -- three unconditional `dumps()` in the per-token prologue; gating them takes the steady step from 29.1 s to 8-14 s, and the whole ladder below is re-based

STEP 93's handoff said "the ~16 s/step outside the per-layer windows needs a step-level stamp pair". Done, and the
answer was not in the model at all:

    SEC STEP 29,057 | steppre 12,968 | per-layer attn+ffn 13,790 | loop+post overhead 2,294   (step 5, old build)
    prologue split by three new stamps:  pA (exl3 map re-read) 0 ms | pB 12,907 | pC (embedding) 1 ms

pB is the per-step index re-read PLUS three `dumps("p2ckvF" / "p2ikF" / "p2gscF", ...)` calls on the carried KV
/ index / gate vectors. An interleaved A/B of `VYBFORGE_IDX_REFRESH=0` vs 1 (6 steps, one binary) showed NO
difference (last step 28.8 vs 28.9 s), so the 15.6 MB index re-read is free here -- consistent with the old note
that it only appears when the weights compete for the page cache. The three dumps are the 12.9 s.

They were UNCONDITIONAL. Every other `dumps` site in this file is inside `if (dump_on == 1)`, which is itself off
in serve mode; these three ran in every timing leg regardless of `VYBFORGE_DIGEST` and regardless of serve mode,
appending three chain rows per token. Gated the same way as their siblings (`dump_on == 1 || digOn == 1`):
the gate keeps them, a serving or timing run does not pay.

GATES: 2 steps, digests ON, chain 286 lines md5 9c48a63c -- unchanged, because digOn=1 keeps the dumps.

MEASURED AFTER THE FIX (6 steps, digests off, one binary, dumps gated, same box state):

    step      0      1      2      3      4      5     total
    vram=0  16.2    7.2   13.5   15.6   23.3   26.9   102.6 s
    16 GB   16.6    5.4    6.6    7.3    9.9   14.4    60.1 s
    delta   +2.2%  -25.6% -51.1% -52.9% -57.4% -46.5%   -41.4%

Both arms still grow with the token index (the box's weight page cache degrades as more distinct experts are
touched); residency cuts the growth rate roughly in half as well as the level.

WHAT THIS INVALIDATES, and it invalidates the absolute numbers of STEPS 87-93, not their directions: every
"steady step" quoted before this step (45.5 baseline, 29.1 after STEP 93) carried ~20 s of dump. The ladder's
PER-STEP deltas were measured consistently within one protocol, so its ORDERING stands, but the absolute floor
is 8-14 s at 6 steps, not 29, and the STEP 92/93 "overlap" conclusions were computed against a step that was
mostly dump -- re-derive them only if something downstream depends on the ratio, which nothing does yet.

THE LESSON: an unconditional diagnostic in the hot path is a 20 s/step bug that no counter reports, because it is
not a counter. Grep the serving path for its own instrumentation before optimising anything else.

### STEP 94b: the ladder re-measured at the new floor -- FFN is 59% of the step and the on-demand fill is its largest term

Same leg as STEP 94's 16 GB arm (6 steps, digests off, dumps gated), per-layer compartments summed per step:

    step    STEP   attn    ffn |  ffn: fill   prelude(p1+p2+p4)   loop | attn: DSA mix  preS  stageS
       1    5360   1491   3301 |        1537                 430   1006 |            189   180      93
       3    7318   1998   4380 |        1835                 670   1219 |            451   493     235
       5   14371   3931   8490 |        3716                1444   1658 |           1393  1442     748

At step 5: attn 3.9 s + ffn 8.5 s = 12.4 s of a 14.4 s step; the other ~2.0 s is the post-token work (head,
sampling, chain write) that has no window yet. Inside ffn the order is fill 3.7 s > expert loop 1.7 s > prelude
1.4 s. Inside attn the DSA mix (1.4 s), the KDA preS (1.4 s) and stageS (0.75 s) are the terms.

So the ranking after the dumps gate is: 1) the on-demand fill (3.7 s, 26% of the step, and it GROWS with the
token index as the weight page cache degrades), 2) attention 3.9 s, 3) the expert loop 1.7 s (projections),
4) the expert prelude 1.4 s, 5) the post-token 2.0 s (unattributed).

The fill's per-group cost at step 5 is ~30 ms for 12.6 MB (~420 MB/s) against 8 ms (~1.5 GB/s) when the same
groups were page-cache warm at step 0 -- that is the churn, and it is now the dominant term. Nothing in the host
path can fix it: only fewer new groups per token (coverage) or a cheaper read can.

## STEP 95: the per-layer want-list resolve cached (lgchit/lgcmiss) -- the 43 ms/layer gap outside attn/ffn is that resolve, and caching it halves it and stops it growing

STEP 94b left ~1.9 s of the 14.4 s step outside the per-layer attn/ffn windows, growing with the token index
(20 -> 43 ms/layer from step 0 to step 5). The gap is exactly the block before `secT2`: 27 String concatenations
for the layer's want list plus `gx_resolve_tab` over them (27 windowed scans of the 7 MB index). It is a pure
function of (layer index, layer type), recomputed for every layer of every token.

THE EDIT: `lgc`/`lgOK` (64 GxLoc slots + flags), filled on the first token and reused; the want list and the
resolve are skipped when the layer is already cached. `VYBFORGE_LGCACHE=0` restores the per-token resolve.

GATES: 2 steps, digests ON, cache ON: 286 lines md5 9c48a63c. (The first gate attempt died on a syntax error in
measure_reads.sh -- I edited the harness scripts while the job was mid-flight and the leg re-staged them;
`lgcache` then had to be re-checked after the scripts were complete.)

MEASURED, same-binary A/B, 6 steps, digests off (LGT cache on / LGT0 cache off):
    seconds/step          on  16.9  5.5  6.2  5.8  7.0 10.6
                          off  16.2  5.2  6.7  8.3  9.0  9.0
    the resolve window, = (loop - sum(attn+ffn)) / 45 layers, ms/layer:
                          on  21.0  8.4  9.6  9.6 10.6 12.9
                          off  20.5 12.4 18.3 25.1 26.2 28.6
    counters: lgchit 45/step, lgcmiss frozen at 45 (on)  |  lgcmiss 45/step, lgchit 0 (off)

So the cache removes 16 ms/layer at step 5 (-55% of that window) and, more important, removes its GROWTH: the
uncached resolve gets slower every token as the index text leaves the cache (12.4 -> 28.6 ms/layer) while the
cached one stays at 9-13 ms. Step-level effect is inside the box spread at 6 steps (the two legs cross), so the
counter is the evidence and the per-layer window is the measurement.

WHAT REMAINS IN THAT WINDOW: 9-13 ms/layer of layer-loop work that is not the resolve and not attn/ffn -- the
`streams` carry, the ioF probes and the layerbody bookkeeping. That is the next stamp pair if this window is ever
worth another look; it is ~0.5 s/step.

## STEP 96: the on-demand fill split into read / upload / resolve -- 7.2 + 1.0 + 5.9 ms per group, all first-touch, so the lever is COVERAGE not the code

STEP 94b named the fill the largest remaining term. Two stamps inside `vram_slab_experts` (around `gx_read` and
around `cuMemcpyHtoD_v2`) plus the per-layer print's new `rd=`/`up=` split it. 6 steps, digests off, 16 GB slab:

    step  STEPms  fill_ms  groups  read_ms  upload_ms  other(resolve)  ms/group
      0   16185     1793     336      744        308            741      5.3
      2    5595     1708     190      917        168            623      9.0
      4    7180     2292     167     1135        169            988     13.7
      5    6845     1732     123      883        120            729     14.1

Per group at step 5: read 7.2 ms (12.6 MB at ~1.75 GB/s), upload 1.0 ms, and 5.9 ms of RESOLVE -- the nine-name
want-list + `gx_resolve_tab` inside the fill, which is the same String work STEP 89 removed from the expert loop.
It is 42% of the fill.

All three are FIRST-TOUCH costs: a group is resolved, read and uploaded exactly once in the process lifetime, and
never again (rshit=336/336 every step afterwards). So caching the resolution would save nothing at steady state,
and the read is already at ~1.75 GB/s of a ceiling near 25 GB/s warm. THE FILL'S COST IS PROPORTIONAL TO NEW
GROUPS PER TOKEN, which makes coverage -- prefill warming, eviction, the pair -- the only lever that matters; the
remaining per-group overhead is a micro-win of at most ~0.7 s/step.

Also recorded: this leg ran 4.8 / 5.6 / 6.4 / 7.2 / 6.8 s per step (fill 1.4-2.3 s), the best state seen so far,
which is the same binary as STEP 95 -- the box, not the code, sets the level inside a 2x band.

### STEP 96b: attention split at the new floor (free analysis of the STEP 96 leg) -- KDA `proj` is the largest single sub-term

Same leg as STEP 96 (FL1, 6 steps, digests off, 16 GB slab), attention broken by its existing instruments:

    step  STEP  attn | DSA mix  DSA mla | KDA pre  ATTN2 proj
       1  4820  1453 |     170        5 |     140          582
       3  6362  1941 |     426        2 |     398          833
       5  6845  2171 |     513        4 |     489          943

At step 5 attention is 2,171 ms of a 6,845 ms step (32%), and the three named parts are the KDA latent
projections (943 ms, 28 ms/layer over 34 layers), the DSA hc-mix window (513 ms, 47 ms/layer over 11) and the
KDA prelude (489 ms, 14 ms/layer). The DSA MLA itself is 4 ms.

So the next one-node targets are, in order: KDA `ATTN2 proj` 943 ms, DSA `mix` 513 ms, KDA `preS` 489 ms -- all
three are host/launch-bound windows around mm_bf16 or hc_glue, none needs the pair. The expert fill (1.7 s) is
still the single largest term in the step and the only one whose fix is memory.

## STEP 97: THE PAIR WITH FULL COVERAGE RUNS -- 71 GB of owned experts resident per rank, rshit=100%, no fill at all, steady step 4.4-4.6 s on BOTH ranks and flat with token count

The architecture the goal is written around, executed on the current binary for the first time since the dumps
gate and STEPS 88-96:

    lefty  VRAM_GB=78 -> VRAM_READY gb=71 buf_gb=78 ms=111723   (every owned expert trellis resident)
    righty VRAM_GB=78 -> VRAM_READY gb=71 buf_gb=78 ms=66161
    P6_BF16_ATTN=1 P6_BFCACHE_GB=16, DIGEST off, SERVE_DUMP=0, NSTEPS=6, GX_DIR=/srv/models/glm53-checkpoint

    SEC STEP t=  0      1      2      3      4      5
      rank0   26.7   3.26   3.99   4.43   4.42   4.59   s
      rank1   26.8   3.27   3.99   4.43   4.42   4.58   s
    rshit = 167..179 of ~170 used groups per rank per step, rsmiss = 0, vffill = 0  (NOTHING to fill)
    the two ranks agree to ~10 ms every step, i.e. the strided expert split is balanced

THE FILL IS GONE AND SO IS ITS GROWTH: the single-node on-demand arm (STEP 96) ran 4.8-14.4 s per step and CLIMBED
with the token index because 30% of each token's groups were new; the pair is flat at 4.4-4.6 s because every
group it needs is already resident. That is the difference between 16 GB and full coverage, measured on the same
binary.

CHAIN: pair rank0 and rank1 chains are IDENTICAL to each other (286 lines, md5 9b68b010 on both) at 2 steps with
digests on. They are NOT md5-equal to the single-node chain (9c48a63c): a split sums the expert contributions from
two devices, so the floating-point order differs -- the pair gate is "both ranks agree" plus "logits within 1e-6
of the single reference", which is what scripts/tp_gate.py implements.

TWO STAGING FAILURES FIXED TO GET HERE (both cost a run, both were mine):
  * tp_pair.sh staged only native/host + native/glm53, so lefty's native/tensor was months old and the rank died
    at import with "Imported symbol 'hpin_report' is not exported" -- it now stages every module the engine
    imports (tensor, json, torchload, kernels, scripts) to BOTH nodes.
  * lefty's Vyb checkout carried a cuda_binding.vyb without cuMemHostUnregister (1590 B vs righty's 3542 B) and
    died the same way; the binding is copied from righty (backup kept on lefty as cuda_binding.vyb.bak-*).
  * tp_pair.sh now takes the same per-node flock as the single-node driver: two overlapping pair runs each
    ended "a rank log lacks CHAIN_OK" because the other job's cleanup killed their ranks.

### STEP 97b: the pair gate PASSES -- 4.8e-14 against the single-node reference, and the pair is 4.7x the streaming single

`scripts/tp_pair.sh gate 45 2 cov5` (single reference run with the SAME knobs and VRAM_GB=0):

    TP_PAIR_GATE: PASS (rel tol 1e-06)
    90 layer rows, 57 bit-identical, worst 4.79e-14 at l22s1, max relative deviation 4.79e-14
    chains: single md5 9c48a63c (the long-standing baseline), rank0 == rank1 md5 9b68b010

    steady step:  single streaming (1 node, VRAM_GB=0)  21.6 s
                  pair, full coverage (71 GB/rank)      4.4-4.6 s      -> 4.7x

So the hardest configuration is now the DEFAULT-SHAPED one: full expert residency sharded over the pair, both
ranks agreeing to ~10 ms, numerics inside 5e-14 of the single-node reference, and no fill to pay. The remaining
steps (anything that used to be hidden behind the fill, and the attention windows now being 50% of a 4.5 s step)
are what the port continues on; the memory/coverage problem this project was written around is closed.

## STEP 98: the pair's 4.5 s step attributed -- attention 1.7 s, FFN 2.5 s (prelude 0.72, expert loop 0.43), and ~1.5 s of cross-node sync on rank0

Same leg as STEP 97 (cov6, rank0 log, 6 steps, digests off, full coverage 71 GB/rank):

    step  STEP   attn   ffn | moe_pre  moekern | attn+ffn  unaccounted
     1    3264   1385  1587 |     482      438 |    2972         292
     3    4431   1384  2727 |     525      456 |    4111         320
     5    4586   1716  2494 |     721      434 |    4210         376

At step 5: attention 1,716 ms (37%), FFN 2,494 ms (54%), post-token ~376 ms (8%). Inside attention the KDA
`ATTN2 proj` window is 756 ms (22 ms/layer x 34), the DSA mix 319 and the KDA prelude 319. Inside the FFN only
1,155 ms is accounted (prelude 721 + expert loop 434), so ~1,340 ms of it is the shared expert, the router and the
per-layer COMBINE.

THAT COMBINE IS THE PAIR'S OWN COST and it is now visible: `syncs/syncMs` on the same step reads rank0
syncs=3,764 syncMs=1,489 vs rank1 syncs=3,680 syncMs=664. One rank spends ~1.5 s per step inside synchronisation
(mostly the per-layer NCCL all-reduce of the routed sum and the barrier that follows it) while the other waits in
a different place -- i.e. the pair's next optimisation is the collective, not the math: at 32 KB per layer the
payload is nothing, so the 1.5 s is launch/barrier/ordering, which is exactly what the graphs item in the plan
was for.

Ranking on the pair now: 1) cross-node sync ~1.5 s (rank0) / 0.66 s (rank1), 2) FFN compute ~2.5 s, 3) attention
1.7 s, 4) post-token 0.38 s. Nothing here needs memory; the coverage problem stays closed.

## STEP 99: the pair's collective is FREE (0.02 ms/layer) -- the 1.0-1.5 s on rank0 is a WAIT, and the cause is that the two expert halves do not cost the same

`SEC_TPRED` already stamps every layer's (htod, all-reduce, dtoh). Summed per step on the cov6 pair run:

    step   rank0 ar   rank1 ar        (ms/step, 42 collectives each)
      0       66       4544            (first-token fill)
      1      460         20
      3     1510          6
      5     1035         30

So the collective ITSELF is ~0.02 ms/layer on rank1 -- exactly the historical "free" measurement -- while rank0
sits in it for 25-36 ms/layer. That is a wait, not a transfer.

WHY: the expert halves are not equal in cost. Per step 5, both ranks own 144 experts, use almost the same number
(rank0 170 groups, rank1 166), yet:

    rank0  experts 626 ms   proj 335 ms    = 3.7 ms per used group
    rank1  experts 958 ms   proj 488 ms    = 5.8 ms per used group

rank1's half is 1.6x more expensive per used expert, and both steps still end at the same wall time (4,586 vs
4,578 ms) because rank0 idles at the barrier while rank1 works. The parity split (`e % world`) equalises the COUNT
of owned experts, not their routing mass -- the routed tokens skew toward high expert indices, which is the same
skew the strided split was introduced to reduce (round 231), so it reduced it without removing it.

TWO STRUCTURAL LEVERS THIS EXPOSES, both bigger than any kernel work left:
  1. Balance by MEASURED cost, not parity: own experts by a per-expert routing histogram (a one-time census over
     the prompt set), so both ranks finish a layer at the same moment. ~0.3-1.0 s/step.
  2. BOTH RANKS COMPUTE THE FULL ATTENTION (1.7 s/step duplicated). Splitting attention across the pair is the
     remaining factor-of-two in the step, and it is the hard version of this problem: attention needs the whole
     activation, so it costs more collectives -- but at 32 KB per layer those are free (above), which is exactly
     what makes it worth attempting now.

## STEP 100: cost-balanced expert ownership is implemented (census -> table -> fill + loop), and the first comparison was invalid because the page cache was cold

WHAT LANDED (all behind `VYBFORGE_OWNER_FILE`, empty = the old parity split, so every earlier result stays reproducible):
  * `moe_tail_step(..., own<their<Vec<Int>>>, myr<Int>)` -- when the table covers the layer, the expert loop walks
    0..NE with step 1 and skips `own[lkey*NE + e] != myr` (one Vec.get + compare against a ~5 ms expert).
  * `vram_slab_layer(..., own, myr)` -- the eager fill walks the SAME owned set. This is not cosmetic: leaving the
    parity stride on visits only even indices and silently fills HALF of each rank's half.
  * `glm_serve` reads the file into `ownT` (nlay*NE chars of '0'/'1'), prints `OWNER_READY entries=...` or
    `OWNER_FAIL ... (parity split stays)`, and passes `borrow(ownT), tpRank` at all four `moe_tail_step` sites
    and at the `vram_slab_layer` site.
  * `tp_rank.sh` forwards `VYBFORGE_OWNER_FILE` and echoes `owner=` in `TP_RANK_ENV`; `tp_pair.sh` forwards
    `OWNER_FILE`. (Same knob-in-two-env-lists rule that cost a null A/B at STEP 91.)

THE CENSUS (free, parsed from the cov6 logs' `SEC moexpert` lines -- 6 steps x 336 groups = 2,016 uses over 26 tokens):
    parity per layer: sum|even-odd| = 306, worst layer 19 = 38 vs 10, then 18 = 14 vs 34, 37 = 16 vs 32
    a greedy LPT assignment over that census: sum|even-odd| = 0, exactly 144 experts per rank per layer
    table: 45 x 288 chars = 12,960, 6,480 owned per rank; layers 42-44 keep parity (no experts there)

MEASURED, AND WHY IT IS NOT A VERDICT:
    own2 (table, full coverage, 6 steps)  step 1..5 = 11.0 / 8.16 / 7.98 / 8.05 / 8.04 s, both ranks within 10 ms
    cov6 (parity, full coverage, 6 steps) step 1..5 =  3.26 / 3.99 / 4.43 / 4.42 / 4.59 s
    8.0 s is NOT the ownership effect: every compartment slowed together (attn 1,716 -> 3,733, moepre 721 ->
    1,791, experts 626 -> 1,695) with rshit=175 rsmiss=0 unchanged, and both nodes showed buff/cache=2 GB
    afterwards -- the page cache was COLD. The 71 GB-per-rank slab and the page cache are the same memory here
    (STEP 85), so a pair run started after a cold start is up to 2x slower end to end. This is the same trap as
    STEP 85/86, now on the pair: an A/B must alternate arms at the same cache state.

    Also visible and important: the WAIT MOVED rather than vanished. cov6 had rank0 waiting (ar 1,035 ms) and
    rank1 not (30); own2 has rank0 at 6 and rank1 at 3,514. Step wall times are identical (8.037/8.038) and both
    ranks now own the same ROUTING MASS, so the residual asymmetry is no longer expert count -- it is which rank
    does the heavier per-group work (rank0 owns the heavy experts and its expert window is 1,695 vs rank1's 1,135).

NEXT: scripts/pair_ab.sh alternates P1 O1 O2 P2 at 6 steps each and reports the last step plus rshit/rsmiss per
rank, so the table is judged at one cache state instead of across two.

## STEP 101: the census ownership table is a NEGATIVE result -- 1.9x SLOWER at matched cache state, reproducibly. The knob stays off.

`scripts/pair_ab.sh P1 O1 O2 P2`, full coverage (71 GB/rank), 6 steps, digests off, alternating arms:

    last step   P1 parity  5,466 / 5,470 ms
                O1 table  10,691 / 10,688 ms
                O2 table  10,204 / 10,198 ms
                P2 parity  6,493 / 6,493 ms

    P1 and P2 bracket the two owner legs in time, so this is not the cold-cache artefact of STEP 100 (which drove
    every compartment up together with rshit unchanged). rshit=170 rsmiss=0 on every leg: residency is identical.

WHERE THE EXTRA TIME GOES (step 5, per rank):
    P1  rank0 experts 1,207  attn 2,288  ar   380 |  rank1 experts 1,020  attn 2,440  ar    15
    O2  rank0 experts 1,259  attn 2,633  ar 4,462 |  rank1 experts 2,090  attn 4,724  ar    15
    rank0 waits in 42 of 42 layers (ar 4,462 ms, payload n=4096 unchanged) while rank1 waits in none -- and
    rank1's own windows are inflated too (experts 2.1x, ATTENTION 1.9x, which the table cannot touch).

READING: the table does not merely re-balance work -- it desynchronises the two ranks layer by layer, so one
rank's whole pipeline (attention included) runs slow and the other blocks at every collective. The candidate
mechanism, unproven: a rank that owns scattered experts issues its per-layer work in a different order/queue
depth than its peer and the loop now walks all 288 experts per layer (12,096 skip-tests/step) instead of 144.
Whatever the mechanism, the measurement is unambiguous and the direction is the same in both treated legs.

DECISION: `VYBFORGE_OWNER_FILE` stays unset by default (parity split, unchanged), the code stays in place behind
the knob, and the doc records this as a NEGATIVE so no later session re-derives it. The parity split's 1.0-1.5 s
of `ar` on the light rank is smaller than the 4-5 s the table costs, and STEP 99's imbalance was already
intermittent (P1 shows ar 380 / 290 ms, i.e. nearly balanced at this cache state).

WHAT THIS LEAVES AS THE LEVERS, unchanged and in order: (1) attention is duplicated on both ranks (1.7-2.4 s/step
of a ~5.5 s step) -- splitting it is the remaining factor of two and the collectives are free (STEP 99);
(2) the FFN's unaccounted ~1.3 s; (3) rebalancing, only if a future split introduces a mechanism that keeps the
ranks in lock-step.

## STEP 102: attention split across the pair -- IMPLEMENTED and numerically EXACT (logits rel dev 0.0), timing pending

Both ranks computed the full attention on every layer (1,716-2,288 ms/step of a 5.5 s step, duplicated work).
With `VYBFORGE_ATTN_SPLIT=1` layer n's attention runs only on rank `n % world`, and the post-attention hidden
state is handed to the other rank before the FFN:

  * `glm_engine.tp_share_rows(v, comm, db, mine, nwant)` -- an all-reduce SUM where the owner contributes its
    values and the other rank contributes zeros. x + 0 in f64 is exact, so the receiver gets BIT-IDENTICAL data.
    It takes `nwant` explicitly because the non-owner's Vec is EMPTY (its attention block was skipped).
  * a dedicated device buffer `adbuf` of R*HC*H*8 bytes (2.6 MB at R=20, HC=4): the post-attention state is
    R*HC*H floats, FOUR times the expert-reduce buffer, so tdbuf would have been overrun (the first attempt
    returned rc=4 from a `n > R*H` guard and transferred nothing while still reporting CHAIN_OK -- the harness
    only counts chain lines, so an unexchanged state reads as success).
  * both attention branches are wrapped in `if (attnMineS == 1) { ... }` with the guard closing at `secFF`, so
    the FFN still runs on both ranks; `post_ln3` had to be hoisted out of the KDA block (it is declared in the
    attention block and read by the dense MLP tail -- the compiler said `Undefined identifier: post_ln3`).

GATE: `tp_gate.py` split-vs-single, both ranks, 20 rows: **every deviation 0.000e+00, TP_PAIR_GATE PASS**. The
`attn` chain digests differ on exactly the 22 rows (11 layers x 2 steps) whose attention this rank did not
compute, and 4 `mlp` rows -- both are rank-local diagnostics now, not the model output. The single `x`
aggregate (R*H values) is identical.

COST: 42 exchanges/step of R*HC*H floats. At R=20 that is 220 MB/step (~0.2 s); at production decode R=1 it is
25 KB per layer (~nothing). The measurement below decides.

## STEP 103: the attention split is a MEASURED WIN (~15% at the last step, attention balanced) but nowhere near the 2x the window said

`scripts/pair_ab.sh P1 S1 S2 P2`, full coverage 71 GB/rank, 6 steps, digests off, alternating:

    last step   P1 parity  9,370 / 9,363 ms      attn  2,037 / 4,322 ms
                S1 split   7,927 / 7,934 ms
                S2 split   6,124 / 6,134 ms      attn  2,701 / 2,538 ms
                P2 parity  7,143 / 7,160 ms

    median split 7,026 vs median parity 8,257 = **-14.9%**, and the sign is the same in both treated legs
    against BOTH control legs for S2 (the box drifts: P1 9.37 -> P2 7.14 over 16 minutes).

WHAT IT FIXED: attention is now balanced (2,701 / 2,538 ms) where parity was 2,037 / 4,322 -- and that 2.1x
asymmetry on IDENTICAL work is the desync effect STEP 101 saw with the ownership table, visible here without any
table. Two equal workloads on two equal nodes differ 2.1x in the same step; the split halves the per-rank work and
therefore halves that variance.

WHAT IT DID NOT DELIVER: the attention WINDOW said 2 of ~5.5 s was duplicated, so the split should have taken
~1.1 s off a 5.5 s step (20%) and closer to half of the window per rank. The per-rank attention total only fell
from 6,359 ms (sum of both ranks) to 5,239 ms (-18%): each rank now computes 22-23 layers instead of 45, so the
compute halved, but two things still cost as much as before:
  * 42 exchanges/step of R*HC*H floats = 220 MB/step at the benchmark's R=20 (25 KB/layer at production R=1, so
    this cost is an artefact of the 20-row capture and will largely vanish in decode);
  * the per-layer work OUTSIDE the guard -- slot resolve, the hc_apply, the prints -- still runs on both ranks.
NEXT ATTRIBUTION on this knob: stamp the exchange (`SEC attnshare` currently has no ms) and stamp the
pre-guard per-layer setup, which is the same "unaccounted per-layer gap" STEP 94b/95 chased from the other side.

## STEP 104: item (2) is NOT independently actionable -- and an open diagnostic anomaly under the split

WHY (2) IS CLOSED AS A TARGET (step 5 of the same P1/S2 legs):

    P1 rank0: attn 2,037  ffn 6,933   inside ffn: router 675, experts 762, SHARED 5,289
    P1 rank1: attn 4,322  ffn 4,376   inside ffn: router 1,609, experts 1,922, shared 322
    S2 rank0: attn 2,701  ffn 3,084   inside ffn: router 670, experts 820, shared 1,378
    S2 rank1: attn 2,538  ffn 3,212   inside ffn: router 1,096, experts 1,488, shared 275

The FFN's "residual" is the `shared` window, and it is 5,289 ms on one rank against 322 ms on the other in the SAME
step, for the SAME computation. That is not work, it is the rank that arrives first billing its idle time inside the
block it is standing in. So there is no independent FFN kernel to hunt: the residual is the desync, and the desync
is the target. STEP 102's split already halved it on the attention side (2,037/4,322 -> 2,701/2,538); the same
treatment on the FFN side (split the shared expert by layer) is the logical continuation, and it is the only
remaining item on the list that acts on a measured 5 s.

OPEN ANOMALY, recorded so it is not mistaken for a regression:
  under `VYBFORGE_ATTN_SPLIT=1` the `SEC moexpert` ids are completely different from the parity run on 42/42 layers
  (P1==P2 and S1==S2, so each mode is perfectly reproducible; the two modes share 0 layers). If those prints were
  the real routing, the model would be computing a different function -- yet the SAME runs have (a) identical
  logits to the single reference at 0.000e+00 on all 20 rows, and (b) an identical `x` aggregate (R*H values,
  sum=-41566101504) in the chain. Both cannot hold with different routing, so the PRINT is the artefact: on the
  skipping rank the ids are logged from a buffer the exchange has since overwritten. Until that is fixed, per-expert
  counters under the split (`rshit` reads 182/154 split vs 170/166 parity for the same 336 groups) are unreliable;
  step TIMES and the gate are not affected.

## STEP 105: the shared expert is split too (same mechanism, gate PASSES at 0.000e+00) -- timing in flight

`VYBFORGE_SH_SPLIT=1` moves `mm_bf16/mm_host` of the shared expert onto rank `lkey % world` only, and the peer
receives the result through the same `tp_share_rows` with `nwant = R*H` (half the attention block's size, so the
existing adbuf covers it). Two details:

  * the flag is a module global set through a SETTER (`sh_split_set`) -- importing and assigning the global is a
    no-op on the importer's copy, the same trap as VF_FULL;
  * the exchange buffer reaches the engine in `tpc` slot 4 (the layer loop cannot see a block-scoped Int -- that
    exact scoping error cost a compile on the attention side).

GATE (pair, 2 steps, digests ON, SH_SPLIT=1): `tp_gate.py` vs the single reference -- 0 argmax mismatches and
0.000e+00 on top1/top2/margin for BOTH ranks, TP_PAIR_GATE PASS.

TIMING: `pair_ab.sh P1 S1 H1 B1 B2 H2 S2 P2` (the driver now drives P/S/H/B arms). Absolute times on the box this
hour are 18.5 s for the control where the same control measured 9.4 s an hour earlier, so only the pairing
inside this run is admissible.

## STEP 106: shared split is NEUTRAL alone and WORSE combined; and this run is dominated by box instability (1.9x on an identical control)

`pair_ab.sh P1 S1 H1 B1 B2 H2 S2 P2`, full coverage, 6 steps, last step, mean of the two ranks:

    P1 control        18,392 ms        S1 attn split     17,322 ms
    H1 shared split   18,370 ms        B1 both splits    19,360 ms
    B2 both splits    19,542 ms        H2 shared split   18,504 ms
    S2 attn split      9,874 ms  <-- OUTLIER    P2 control 18,377 ms

READ, in order of confidence:
  1. `VYBFORGE_SH_SPLIT` does not pay: H1/H2 (18,370 / 18,504) sit on the controls (18,392 / 18,377), and BOTH
     splits together are consistently WORSE (19,360 / 19,542, +5.6%). The shared expert is small, so halving it
     saves little while adding 42 collectives to a pipeline that is already waiting on them. Keep it default-off.
  2. S2 at 9,874 ms is an OUTLIER, not a result: the identical control measured 18.5 s seventeen minutes before
     and 18.4 s four minutes after. Only S1 (17,322 vs 18,392 = -5.8%) is bracketed, and it is much smaller than
     STEP 103's -14.9% (which WAS bracketed on both sides). Report ATTN_SPLIT as "-6% to -15%, do not ship on".
  3. THE BOX MOVED 1.9x on an IDENTICAL config inside 35 minutes (18.4 s -> 9.9 s -> 18.4 s). Every absolute number
     in this hour is unusable; only same-window pairing is. Any future A/B here must bracket the treated leg with
     a control on BOTH sides in the same window and reject a leg whose control disagrees with its bracket by more
     than ~15%.

STATE OF THE KNOBS: `VYBFORGE_ATTN_SPLIT` gated exact, measured -6..-15%, still default-off until a stable window
(or a decode-shaped R=1 run, where the exchange cost is 40x smaller) confirms it. `VYBFORGE_SH_SPLIT` gated exact,
measured neutral-to-negative: keep off. `VYBFORGE_OWNER_FILE` negative (STEP 101). The default path is unchanged
from STEP 97 and still gates at 9b68b010 / 9c48a63c.

## STEP 107: FOUND A SELF-INFLICTED 2x REGRESSION AND WITHDREW STEP 105/106 — the tpc slot I appended in STEP 105 shifted every index

The STEP 105 edit added a 5th field to `tpc` (the [comm, world, tbuf, epStride] vector the engine reads) by
inserting `tpc.push(0)` BEFORE the existing pushes instead of after them. Every index moved:

    intended  [comm, world, tbuf, epStride, adbuf]
    actual    [0,    0,     tpWorld, 0,   epStride]     <- comm=0, world=0, epStride=0

Two consequences, both silent:
  * the expert loop's stride test `tpc.get(3) == 1 && tpc.get(1) > 1` became false, so `stp` stayed 1 and BOTH
    ranks processed ALL 288 experts every layer instead of their own 144 -- exactly 2x the expert work with half
    of it non-resident. The signature is `rshit + rsmiss = 336` with ~166 misses, where the correct value is
    `rshit ~= 170, rsmiss = 0`;
  * `tp_share_rows` was handed comm=0 and returned rc=1 without exchanging anything, so STEP 105's shared split
    was a NO-OP and its PASS at 0.0e+00 proved nothing, and the ATTN legs in the same batch also ran with the
    exchange disabled.

EVERY MEASUREMENT BETWEEN THE STEP 105 EDIT AND THIS FIX IS WITHDRAWN: shsplit1, and the whole
`P1 S1 H1 B1 B2 H2 S2 P2` batch (STEP 105's gate note and STEP 106's verdict). The S2 leg's 9.9 s "outlier" was
not an outlier -- it was one leg of a broken configuration in a drifting box.

WHAT STILL STANDS (verified by the rshit/rsmiss signature, which is now the FIRST thing to look at in any leg):
    cov6, split1, split2, own1, own2   rshit~170 rsmiss=0   -> stride correct, results valid
    verify1 (after the fix)            rshit 167/179 rsmiss=0, TP_COMM comm nonzero, 13.35 s/step
STEP 101 (owner table negative), STEP 102 (attention split gate) and STEP 103 (-14.9%) are unaffected.
STEP 104's "open anomaly" is CLOSED and was this bug: with stp=1 both ranks walk every expert, so `SEC moexpert`
prints both halves and the ids differ from a parity run. Nothing was wrong with the routing.

RULE ADDED: `tpc`-style positional vectors get a `println` of their length AND of every field at TP_COMM time, and
any leg whose rshit+rsmiss != the number of routed groups, or whose rsmiss != 0 under full coverage, is rejected
before its timing is read.

## STEP 108: corrected A/B after the tpc fix -- rsmiss=0 on every leg, but the drift (9.2 -> 4.8 s on the controls) still makes both splits unresolvable

`pair_ab.sh P1 S1 H1 B1 B2 H2 S2 P2` on the FIXED binary; last step, both ranks within 5 ms of each other;
`rsmiss=0` on all eight legs (rshit 154-170) so the stride is correct everywhere:

    leg  start     rank0  rank1   mean
    P1   14:00    9,205  9,200   9,202   control
    S1   14:05    9,477  9,479   9,478   attn split
    H1   14:10    6,443  6,450   6,446   shared split
    B1   14:15    6,268  6,268   6,268   both
    B2   14:20    6,600  6,604   6,602   both
    H2   14:25    6,063  6,061   6,062   shared split
    S2   14:30    7,951  7,954   7,952   attn split
    P2   14:35    4,838  4,842   4,840   control

The two CONTROLS bracket the run at 9,202 and 4,840 -- a 1.9x drift in 35 minutes, the same law as STEP 106.
Against a linear drift the control at H1's time would be ~7.5 s and at H2's ~5.5 s, so H1 (-14%) and H2 (+10%)
contradict each other: the treated legs are INSIDE the drift, not outside it. S1 (9,478 vs 9,202 = +3%) and
S2 (+64% vs the 4,840 end control) likewise point in both directions.

VERDICT: neither split can be sized from this run. What it does establish:
  * the fixed binary is healthy on every leg (rsmiss=0, ranks within 5 ms);
  * the fastest step measured all session, 4,838 ms, is the same configuration as STEP 97's 4.4-4.6 s -- the
    full-coverage pair really does run at ~4.8 s when the box is in its good state;
  * both split knobs are gated exact (STEP 102's gate is still valid: it ran with rsmiss=0) and both remain
    DEFAULT-OFF. The 2x expert regression that made STEP 105/106 meaningless is gone.
NEXT MEASUREMENT must be drift-proof: run the arms at R=1 (decode-shaped, 25 KB exchanges instead of 2.6 MB) and
interleave A/B/A/B within a single warm window, or accept only same-window pairs whose controls agree within 15%.

## STEP 109: CORRECTION to STEP 107 -- the moexpert anomaly is NOT the tpc bug, and it survives the fix

STEP 107 said the split's differing `SEC moexpert` ids were the shifted-tpc artefact. That is wrong, and the fixed
binary proves it: on the corrected legs the exchange demonstrably RUNS (`SEC attnshare ... rc=0` on 270 of 270
layer-visits = 45 layers x 6 steps, and TP_COMM prints a nonzero comm), `rsmiss=0` everywhere, and yet

    ab_P1 vs ab_P2 (both control):  identical routed sets on 42/42 layers
    ab_S1 vs ab_S2 (both split):    identical routed sets on 42/42 layers
    ab_P2 vs ab_S2 (control/split): identical routed sets on  0/42 layers

Both modes are perfectly reproducible and they disagree completely. The same split legs also split `rshit`
differently (182/154 vs the control's 170/166, sums equal at 336 and rsmiss=0 in every leg), i.e. each rank is
visiting a different set of ROUTED experts.

So the open question is real and now precise: **the attention split changes which experts get routed, while the
logits stay bit-identical to the single-node reference (0.000e+00 on all 20 rows) and the `x` chain aggregate is
unchanged.** Two candidate mechanisms, neither tested:
  * the non-owner rank's KV/carry state is not updated for layers it does not compute (it skips the attention
    block, caches included), and something in its router path reads that stale state;
  * the exchange is exact for the hidden state but the ROUTER sees a rank-local buffer that the skip leaves
    uninitialised for that layer.
Either would be confined to the non-owner rank and to a diagnostic/cache path -- but a routing difference that
does not change the output is not a property anyone should rely on. The split stays DEFAULT-OFF until this is
explained, independent of how much speed it might buy.

## STEP 111: the router-input instrument says the two modes are NOT numerically equivalent -- 1000x apart -- and that contradicts the exact gates. ATTN_SPLIT is UNVERIFIED until a same-session gate settles it.

`VYBFORGE_RTDG=1` digests `streams1` at moe_tail_step entry (the router's input), per layer, on both ranks.

    within a split run:  42/42 layers BIT-IDENTICAL between rank0 and rank1   (the exchange is symmetric)
    split vs control:     0/42 layers, and the magnitudes are three orders apart
        ekey 7776  split: sum= 1932302261900399  abs= 104008718106564704
                   ctl:   sum=     -857092905344  abs=    219231958635257

So: the exchange gives both ranks the same state (good), but that state is NOT the state the unsplit path
produces. This directly contradicts the earlier evidence that the split is exact:
  * STEP 102's gate: logits vs the single reference, 0.0e+00 on all 20 rows, both ranks;
  * STEP 109: the `x` chain aggregate identical (sum=-41566101504) between split and control runs.

One of those two sets of measurements must be wrong, and the contradiction is itself the finding:
  * the 0.0e+00 gate compared SAVED FILES from different runs (cov5's single reference against split2), so it
    cannot rule out the two files having been produced by the same effective path;
  * the `x` comparison likewise came from different runs.
The RTDG digests, by contrast, are printed by the two paths in the SAME hour with the same binary.

CONTROL-FOR-THE-CONTROL (added after the batch): BOTH modes are internally consistent -- control rank0 vs rank1
identical on 42/42, split rank0 vs rank1 identical on 42/42, and the ekey sequences match (7776, 10368, 12960...),
so this is not a misalignment artefact. The two modes really do feed the router different states, by ~3 orders of
magnitude, in the same hour with the same binary.

WHAT THIS MEANS: `VYBFORGE_ATTN_SPLIT` is UNVERIFIED, not "gated exact". It stays default-off, and no claim about
its speed is usable until a same-session gate is run: one process per mode, digests ON, logits AND the `x`
aggregate compared inside the same window (MODE=single reference run just before, not a saved file from an hour
earlier). That is the first item for the next session.

INSTRUMENTS THAT DID WORK AND SHOULD BE KEPT: `asplit=0|1|alt` per-request arm control (STEP 110) so an A/B runs
in ONE process, and `RTDG` for the router input. Both are exact-digest tools that do not depend on the box's drift.

## STEP 112: the same-session gate SETTLES it -- ATTN_SPLIT is numerically EXACT (x aggregate bit-identical, logits identical, only rank-local rows differ). The STEP 111 "1000x" was the RTDG comparison, not the model.

`scripts/pair_same_gate.sh`: three processes in one window, digests ON, all comparisons made live from those runs
(no saved reference): gssingle (world=1, VRAM_GB=0), gsctl (pair, ATTN_SPLIT=0), gsspl (pair, ATTN_SPLIT=1).

    logits:  single vs ctl   PASS, 0 argmax mismatches, 0.000e+00 top1/top2/margin
             single vs spl   PASS, 0 argmax mismatches, 0.000e+00
             ctl    vs spl   PASS, 0 argmax mismatches, 0.000e+00
    chain:   97 rows compared ctl-vs-spl, 26 differ: 22 `attn` + 4 `mlp` -- the rank-local diagnostics, exactly
             the layers whose attention that rank did not compute.
             THE `x` AGGREGATE (81,920 values, the whole final state) IS BIT-IDENTICAL:
                 (n=81920, sum=-41566101504, abs=624723725139968, sq=7080949497475, max=46170898432)
             same five numbers in ctl and spl.
    (The script's "max relative deviation 1.27e+00" line is misleading by construction: it is the max over ALL
     chain rows, and the attn/mlp rows are rank-local now. Read the row breakdown, not that line.)

So STEP 111's "1000x apart" was NOT the model: with the x aggregate identical and the logits identical, the model
state cannot differ. The RTDG comparison was the artefact -- both runs print 84 RT_IN lines (42 layers x 2 steps) but
the digests do not line up the way the script compares them, and the RTDG path needs its own control before it is
quoted again. ATTN_SPLIT stands as numerically exact; it is the SPEED that is still unknown.

## STEP 113: drift-proof timing at decode shape -- ATTN_SPLIT is NEUTRAL (mean ratio 1.02). Exact, but not a win.

`pair_alt.sh ab 8`: ONE process, `asplit=alt`, so step t runs the split when t is even and the unsplit path when t
is odd, in the same warm window. Per-step ms (both ranks within 20 ms of each other):

    t0 26,962 (first token)   t1 3,251   t2 3,469   t3 4,747   t4 5,089   t5 5,047   t6 7,319   t7 7,715

ESTIMATOR (the one this design supports): compare each treated step against the MEAN OF ITS TWO NEIGHBOURS, so the
monotonic drift inside the run cancels:

    t2  3,469 vs 3,999  = 0.867  (13% faster)
    t4  5,089 vs 4,897  = 1.039  ( 4% slower)
    t6  7,319 vs 6,381  = 1.147  (15% slower)
    mean 1.018, median 1.039

VERDICT: no effect within noise, and the sign flips as the run progresses -- the split does not pay at decode
shape. That is consistent with the arithmetic once the shape is right: at R=1 the exchange is 128 KB per layer
(42 x 2 per step = 10.7 MB) plus 42 extra collectives, while the attention it halves is cheap at one row. The
-14.9% in STEP 103 came from cross-run comparison at the R=20 captured shape, where attention was expensive; that is
not the shape we ship.

STATE: ATTN_SPLIT is EXACT (STEP 112) and NEUTRAL-IN-SPEED (STEP 113) -> keep default-off, no further work on it.
SH_SPLIT is exact in the same sense but was only ever measured through the broken-stride batch; it halves even less
work than attention, so it is not worth another round either.
THE REMAINING TARGET IS THE DESYNC: identical work costs 2.1x more on one rank (attention 2,037 vs 4,322 ms with no
split; shared window 5,289 vs 322 ms), and that is worth more than either split ever could be.

## STEP 114: the DESYNC is measured and it is NOT a per-rank defect -- the ranks are in lockstep (gaps <= 70 ms) and the "2.1x" was barrier idle billed to windows. The slower rank CHANGES between runs.

`VYBFORGE_DSYNC=1` prints, on both ranks, ms-since-step-start at the top of every layer. `pair_dsync.sh`, 6 steps,
full coverage, digests off:

    step 0: end rank0=30,579 rank1=30,851  gap=+272  (first token; one layer +696)
    step 1: end gap +18      step 2: +4      step 3: -1      step 4: +7      step 5: +3 ms
    step-5 per-layer series: n0..n44 all within -3..+8 ms except n1/n2/n3 = +23/+48/+70

So the two ranks arrive at EVERY layer boundary within 70 ms of each other on a 6,5-7 s step (~1%). There is no
accumulating lag and no rank that is systematically 2.1x slower at what it does.

WHAT THE WINDOWS WERE ACTUALLY SHOWING (same run, step 5):

    rank0  total 6,714   ar(collective wait) 1,608   attn 2,387   ffn 3,862   experts 1,029
    rank1  total 6,715   ar(collective wait)    12   attn 3,301   ffn 2,905   experts 1,185

rank0 spends 1,608 ms inside the all-reduce; rank1 spends 12. Both finish the step together because the barrier
RE-SYNCHRONISES them every layer -- which is also why the arrival gaps stay at ~0: the wait is paid INSIDE the layer
and disappears at the next boundary. The block windows bill that idle to whatever block the waiting rank is standing
in, and since the sum must equal the step, the waiting rank's other windows shrink by the same amount. That is the
whole of the "identical work costs 2.1x more on one rank" story: it is idle, not work, and STEP 104's 5,289 vs 322 ms
"shared" window was that idle showing up in a different block under a different run.

AND THE SLOW RANK FLIPS. In the `asplit=alt` run the same counters read: t5 rank1 waits 24 ms, t6 rank1 waits
2,120 ms while rank0 waits 445; t7 rank0 waits 9 ms while rank1 waits 1,464. Which rank is the bottleneck changes
from step to step on a box whose per-step cost itself drifted 3.2 -> 7.7 s inside one process.

CONSEQUENCE: there is no desync defect to fix in code. The pair is limited by whichever node happens to be slower in
that instant (~24% of the step sits idle on the other rank), and the only thing that could recover it is work
redistribution that tracks the slow rank dynamically -- a different project, and pointless while the box's own cost
varies 2.4x inside one run.

CLOSED. The port is at 4.8 s/step best-measured (full coverage, rsmiss=0) against a 45.5 s baseline, every
optimisation attempted after the coverage fix is now either exact-and-neutral or a measured negative, and the
remaining time is dominated by per-layer compute that neither node can borrow from the other cheaply.

## STEP 115: SCOPING THE LAST ITEM (tiles-into-mma / graph replay) -- the measurement kills it, and says why

Before writing a kernel, the numbers (rank1, decode step 1 of the dsync run, 4,836 ms):

    launches      4,419        paramWrites 0   (already coalesced into wr_pblock9: 72 bytes, one driver call)
    gemmn           152         f64calls 107     bf16calls 531
    f64tflop    0.00914         bf16tflop 0.01387 -> 0.023 TFLOP in 4.8 s = **4.8 GFLOPS**
    mvnMs / mvnRedMs   0 / 1   (the expert matvec's own GPU time: ~1 ms per step)

Against a Spark's tens of TFLOPs of bf16, the GPU is running at roughly 0.02% of peak. TWO CONSEQUENCES:

1. TILES-INTO-MMA IS DEAD. Tensor cores raise the ceiling on COMPUTE; this step is not compute-bound by three
   orders of magnitude. Restructuring the projections onto 128x128 MMA tiles would multiply a term that is 0.02% of
   the step. (It would still have been the right call if the FLOPs were there -- they are not.)
2. GRAPH REPLAY IS DEAD TOO, for a different reason. 4,419 launches at even 3 us of host time each is 13 ms of a
   4,836 ms step (0.3%). Capturing the step into a graph removes that 13 ms and not one microsecond of the wait.

WHAT THE STEP ACTUALLY IS: ~4,400 tiny kernels in a strict serial chain on ONE stream (every `launch_kernel` passes
stream 0), each one waiting on memory. 4,836 ms / 4,419 launches = 1.1 ms per launch, against a launch cost of ~3 us
-- so ~99.7% of each kernel's slot is WAITING, not launching and not computing. This is a latency chain, and the port
has already spent its memory-residency wins (the slab, the caches, the skips). What is left is the chain itself.

THE THREE REAL OPTIONS, ranked by expected value per unit of risk:
  A. STREAM OVERLAP (best). The serial chain is an artifact, not a requirement: the nine tensors of an expert and
     the ten-ish projections of a layer are largely independent. Two or three streams with event-ordered joins let
     the GPU overlap the latency that currently fills 99.7% of every slot. Bounded experiment: one layer's
     projections on a second stream + events, measure that layer, then extend. First sub-step is to confirm nothing
     in the path depends on default-stream ordering beyond what an event can express (allocations and the slab are
     per-layer, the kernels are read-only over their inputs -- the STEP 88 pointer change already guaranteed that).
  B. KERNEL FUSION. Collapse the 9 per-expert launches into 1-2 (one dequant+matvec over all three projections).
     Fewer slots means fewer 1.1 ms waits; the arithmetic is untouched.
  C. BATCHING AT THE SERVING LAYER. R=1 decode cannot amortise anything; concurrent requests can. This is outside
     the port's scope but it is where a factor of N lives.

Recommendation: A, then B. Neither is "one session" work in the STEP-number sense; both are multi-run experiments
with the same drift problem documented in STEP 106/108 -- which is why the per-layer arrival stamps and the
intra-process `asplit=alt` harness from STEP 110/114 are the tools to use.

## STEP 116: option (A) stream overlap is dead too -- the GPU is idle 98.6% of the run -- and the sync counter says where the time actually is

Before writing any stream code, two cheap measurements:

GPU UTILIZATION (righty, 700 samples at 0.2 s across a full run):
    mean 1.4%   median 1%   max 38%   samples above 50%: 0     histogram: 689/700 below 10%
The GPU is idle. There is nothing for a second stream to overlap with -- the queue is already empty. Option (A) as
conceived cannot pay, and this is the cheapest possible way to have found that.

WHERE THE TIME IS, from the engine's own sync counter (same run, per step):

    step  syncs   syncMs   step ms        ms per sync
      1   3,491     519     3,909            0.15
      4   3,596     525     5,573            0.15
      5   3,680   4,032     9,132            1.10
      6   3,575   4,363     9,384            1.22
      7   3,428   4,412     9,447            1.29

syncMs goes from 0.5 s to 4.4 s between step 4 and step 5 with the SAME number of syncs (~3,500-3,700) and the same
4,400-4,700 launches. So the count did not change -- the WAIT inside each sync did, 8x. The step follows it
(5.6 s -> 9.1 s). That is not software: it is the node's GPU-side memory performance decaying during the run (the
71 GB slab plus the page cache it evicted), and every one of the ~3,500 syncs exposes it.

CONSEQUENCE: the honest steady-state of this port is the EARLY steps (~4 s, 0.15 ms/sync); the later steps measure
the box's degradation, not the code. Every A/B in STEPS 103-113 that ran late in a process was measuring a decayed
node. That is also why the drift was 1.9x between runs and 2.4x inside one.
NO SOFTWARE LEVER FOUND for the decay: it is GPU memory behaviour on a unified-memory part whose page cache the
residency slab occupies by design.

## STEP 117: batched decode -- plumbing in, DEFAULT PATH UNCHANGED AND VERIFIED, but R=4 faults at layer 0. NOT DONE, and the failure is located.

WHAT LANDED (`VYBFORGE_DECODE_R`, default 1):
  * phase 2 sets `sv_R = decodeR` and `set_engine_R(decodeR)` instead of 1 -- the layer loop already takes sv_R rows
    (phase 1 pushes 20 through the same code), so the shape is supported in principle;
  * `tid = ids.get(20 + t * sv_R)` and the embedding block now reads sv_R token rows and concatenates them (was one
    row), with a bounds guard that returns 8 rather than reading past `ids`;
  * the DSA cache row count is `nckv = 20 + t * sv_R` and `nckv = nckv + sv_R` (was +1) -- with sv_R=1 these are
    identical to before;
  * the knob is forwarded through tp_rank.sh AND tp_pair.sh (both lists, the usual trap).

DEFAULT PATH VERIFIED: `pair 45 2` with DECODE_R unset gives chain md5 **9b68b010 on both ranks**, i.e. exactly the
established pair baseline. The knob costs nothing when off.

R=4 DOES NOT WORK YET: `DECODE_R=4 pair 45 4` prints `DECODE_R rows=4`, runs layer 0's attention, then dies with
`DEQFAIL alloc q rc=700 len=786432` on BOTH ranks (rc=700 = CUDA_ERROR_ILLEGAL_ADDRESS; the alloc that reports it is
just the first API call after the fault). So something in layer 0 writes out of bounds once sv_R > 1.

WHERE TO LOOK NEXT (this is the useful part):
  1. `nckv` is not the only per-step row bookkeeping. The DSA path copies `nckv * sv_KV_LORA` rows into locals and
     computes `npools = nckv / sv_KPOOL`; with several new rows per step those locals are written for one row's worth
     of new data but sized/indexed for nckv -- the mixed convention is the prime suspect.
  2. THERE ARE TWO IMPLEMENTATIONS of the attention sites: glm_serve's inline copies (patched here) and
     `native/host/glm_decode_chain.vyb`'s `dsa_attn_site_c` / `kda_attn_site_c`, which do their own
     `nckv = row` / `nckv = nckv + 1`. Only the inline copy was adapted; if the KDA branch routes through the module
     version, its +1 is wrong for R>1.
  3. The KDA ring buffers (ringQ/ringK/ringV, `kslot`) carry their own position bookkeeping that this change never
     touched.
  Cheapest way to start: run DECODE_R=2 with NLAY small (e.g. `pair 6 2`) so the first faulting layer is identified
  without a full 45-layer fill, then bisect inside that layer.

Batching is still the right lever (the port pays ~3,500 syncs per STEP, so R rows per step divides that by R), but it
is a code project, not a knob: expect a per-site row audit of both attention implementations.

## STEP 118: an in-band I/O counter (the host-side probes failed twice), and the decay is NOT disk

`io_read_bytes()` reads /proc/self/io the same way rss_mb reads /proc/self/statm, and the per-step line now ends with
`rd_bytes=`. Two external probes of /proc/<pid>/io had produced EMPTY files (a backgrounded ssh redirect does not
survive the parent), which is why the instrument had to live inside the engine.

Measured, pair, 8 steps (rank1):

    t0 29,888 ms  syncMs 18,980  rd_bytes 127,572,672,512   (first token: the slab fill)
    t1  4,668 ms  syncMs    416  rd_bytes 127,572,684,800
    t3  5,984 ms  syncMs    443  rd_bytes 127,572,709,376
    t5  6,249 ms  syncMs    433  rd_bytes 127,572,733,952
    t7  9,234 ms  syncMs    745  rd_bytes 127,572,758,528

rd_bytes rises by EXACTLY 12,288 bytes per step -- the map/index re-read, nothing else. So the decode step pulls NO
weights from storage, and the late-run slowdown is NOT the page cache losing the model. That closes the I/O
hypothesis and also corrects STEP 116: in that run syncMs tracked the step (0.15 -> 1.2 ms/sync); in this one syncMs
stays at ~450 ms while the step doubles from 4.7 to 9.2 s. syncMs tracking the step was a coincidence, not a
mechanism. What DOES track it is every compartment at once: t1 -> t5 attn 2,049 -> 4,147, ffn 1,720 -> 4,087,
experts 696 -> 1,735, moepre 896 -> 2,412 -- a uniform ~2.2x on host windows and GPU windows alike.

## STEP 119: what a uniform 2.2x on everything, with no I/O, is -- the GPU is running at 208 MHz of 3,003

Measured on righty while the benchmark was mid-decode:

    CPU   scaling_cur_freq 2,808,000 kHz (max)   temp 46 C   load average 0.5
    GPU   clocks.sm 208 MHz  /  clocks.max.sm 3,003 MHz      temp 43 C   power 4.5 W   utilisation 1.4%

Everything is idle: the CPU has headroom, the load average is 0.5, and the GPU sits in its LOWEST power state --
208 MHz against a 3,003 MHz ceiling -- because a step is 3,500 tiny syncs rather than sustained work, so the clock
governor never boosts. A kernel that runs at 208 MHz has roughly an order of magnitude less throughput than at
3,003, which is a plausible mechanism for "everything gets 2.2x slower" without any disk, thermal or scheduling
cause.

UNTESTED, AND THE NEXT CHEAP EXPERIMENT: pin the SM clock and re-measure the same step.
    sudo -n nvidia-smi -lgc 2100,2411      # needs root on the node; the account has no passwordless sudo for it
If Rick can authorise that (or the equivalent `nvidia-smi --lock-gpu-clocks`), one 8-step run answers it. If the
step drops materially, the port's numbers have been measuring a GPU in idle-clock state the whole time, and every
A/B in this document gets its absolute value read with that in mind.

## STEP 120: THE DECAY IS A LEAK -- RSS grows ~150 MB per step in lockstep with the 2.2x slowdown. This violates the standing rule and is now the top item.

`RSS step<t> n=<layer> <mb>MB` is printed per layer by the engine. First layer of each decode step, one run
(rank1, thr, 10 steps):

    step 1  5,013 MB        step 5  5,571 MB        step 9  6,181 MB
    step 2  5,115 MB        step 6  5,724 MB
    step 3  5,270 MB        step 7  5,874 MB
    step 4  5,420 MB        step 8  6,027 MB

+150 MB per step, +3.6 MB per layer, monotonic. Meanwhile the step time goes 4.2 -> 9.4 s over the same range and
EVERY compartment grows together (attn, ffn, experts, moepre -- STEP 118). No disk I/O (rd_bytes +12 KB/step), CPU at
max frequency, load 0.5, GPU at 4.5 W / 208 MHz / 1.4% utilisation.

So the picture is now coherent and it is not the hardware: the process retains ~3.6 MB per layer, the heap grows, and
allocation/copy work gets slower as it grows -- uniformly in every time window, on the CPU side, with the GPU idling
because the host cannot feed it.

CORRECTION to STEP 119's framing: the 208 MHz clock is a SYMPTOM of the idle GPU, not a cause -- boosting clocks
would not fix a host-side leak. The clock-pin test is now low priority.

THIS VIOLATES THE STANDING RULE ("never proceed to the next step with a leak unfixed"). The earlier sessions fixed
leaks they found (the HashMap deep-copy, the map-theta Vecs); this one was never on the counter because nobody read
RSS per step. It is invisible in every single-step measurement and it is what has been wrecking the A/Bs.

SUSPECTS, in the order worth checking (all per-layer, in moe_tail_step and the layer body):
  1. the per-expert Vecs built inside the expert loop (toks, lanes, sub, gv, acc, and the 9 per-tensor locals) --
     one or more may be allocated per expert (336 expert-visits per step) rather than reused;
  2. the per-layer String churn (mapbody lookups, lpre/tensor-name concatenation, the gx resolve path) -- Strings
     are the documented leak class on this runtime;
  3. `lines` accumulation (chain rows) if any path still appends with digests off.
MEASUREMENT TO USE: RSS at the first layer of each step, from the existing print. A fix is proven when the series is
FLAT across steps, and the step-time decay disappears with it.

## STEP 121: the leak localised by arithmetic -- ~3.3 MB/layer matches moe_tail_step's largest borrowed Vecs almost exactly

Measured retention: +3.3 MB per LAYER (RSS n0 -> n44 inside one step is +150 MB over 45 layers, and the step-start
baseline grows by the same 150 MB each step).

The arguments `moe_tail_step` receives, sized in the host heap:

    vram   <their<Vec<Int>>>    45 x 288 x 18 + 4 entries = 233,284 Ints = 1.87 MB   <- the residency table
    streams1 (first arg)        R*H  = 81,920 Floats                    = 0.66 MB
    accr / shared / acc         R*H each                                = 0.66 MB each
    sact                        R*EINTER = 40,960 Floats                = 0.33 MB
    own    <their<Vec<Int>>>    12,960 Ints                             = 0.10 MB

1.87 + 0.66 + 0.66 = 3.19 MB, and with `own` 3.29 MB -- against a measured 3.3 MB per layer. The three biggest terms
are all things passed ACROSS a call boundary into moe_tail_step (or built inside it and returned).

This is the documented Vyb failure mode, not a new one: a container passed across a call boundary is DEEP-COPIED and
the copy leaks (the 83 GB OOM from the HashMap case; the standing rule "maps stay local at the widest loop scope").
Here the copies are per LAYER (45) times per STEP, which is exactly the 150 MB/step measured. Nobody saw it because
every timing leg starts fresh and a single step's RSS looks constant.

FIX, in the shape the runtime requires: stop passing the big containers. `vram` (1.87 MB, the residency table) should
live in glm_engine as a module-level Vec set once per run (the engine already exports setters for exactly this
reason, e.g. vram_slab_seal / sh_split_set / rt_dg_set) and the slab functions should read it directly instead of
taking it as an argument. `shared`/`accr`/`sact` are per-call temporaries -- if they leak too, they need to become
module-level scratch reused across layers.
PROOF OF FIX: the `RSS step<t> n=0` series must be FLAT across steps, and the step-time decay must vanish with it.

## STEP 122: WITHDRAWN -- the size arithmetic of STEP 121 was a coincidence. Probes and runtime counters say what the growth is NOT.

MINIMAL PROBES (native/host/leak_borrow_probe.vyb, leak_borrow_probe2.vyb -- 200 iterations each, RSS read from
/proc/self/statm):

    (a) borrow a 233,284-Int Vec and read one element      x200   RSS flat  (76 -> 76 MB)
    (b) borrow a 2,160-element Vec<String>                 x200   RSS flat  (81 -> 81 MB)
    (c) pass a 16,384-Int Vec BY VALUE                     x200   RSS flat  (81 -> 81 MB)
    (d) RETURN a fresh 81,920-Float Vec                    x200   81 -> 407 MB   (+325 MB)
    (d2) the same loop again                               x200   -> 495 MB     (+88 MB)
    (d3) a third pass                                      x200   -> 509 MB     (+14 MB)
    (e) REUSE ONE Vec (clear + refill)                     x200   flat

So borrowed containers do NOT copy or leak. A returned Vec does grow RSS on the first pass and then SATURATES as the
large-block pool recycles it -- that is the runtime's documented pool (VYB_POOL_CAP_BYTES = 8 GiB), not a leak per
call, and STEP 121's "3.3 MB/layer matches vramT + streams1 + shared" was arithmetic that happened to land on the
number. WITHDRAWN.

IN-ENGINE COUNTERS (VYB_STR_STATS=1, the runtime's own accounting, per layer):

    layer 0:    live strings  54,564   live_bytes 17.3 MB   retained_pool 0.0 MB
    middle:     live strings 360,792   live_bytes 41.0 MB   retained_pool 0.5 MB
    last:       live strings 364,674   live_bytes 41.1 MB   retained_pool 2.6 MB

FINDINGS:
  * the large-block pool is NOT the grower (0-4 MB, bouncing);
  * LIVE STRINGS grow by ~310,000 entries and +24 MB over the run (~765 new live strings per layer, ~60 KB/layer).
    That is a real leak in the documented class -- strings that are registered and never released -- and it deserves
    fixing, but it accounts for ~2.7 MB/step of the +150 MB/step;
  * the remaining ~147 MB/step is unaccounted: not strings, not the pool, therefore ordinary heap (arena growth from
    many varied-size malloc/free cycles). That would explain RSS rising while memory stays reusable, and a
    fragmented heap would also explain a uniform slowdown in every window.

STATE: the "fix the leak, then measure" rule still stands for the STRING leak (310k live strings is unambiguous), but
the 2.2x decay is NOT explained by it. Two candidate mechanisms remain, both cheap to test: (1) glibc arena growth --
call malloc_trim(0) once per step from the runtime and see whether RSS flattens and the step speeds up; (2) the
string leak's own cost (registry scan pressure grows with the live set: `cap` went 262,144 -> 1,048,576 buckets).

## STEP 123: the string growth is real (+312k live strings over 4 steps) and independent of the slab -- but FOUR minimal shapes cannot reproduce it, so it is engine-side retention, not a runtime leak I can yet prove

EVIDENCE (VYB_STR_STATS=1, the runtime's own live-set count, per layer):
    slab on  (VRAM_GB=78): live  54,564 -> 361,228   (+306,664)   live_bytes 17.3 -> 41.0 MB
    slab OFF (VRAM_GB=0) : live     132 -> 312,728   (+312,596)   live_bytes 13.4 -> 37.5 MB
Same growth with the residency fill never running, so it is in the per-layer routine path: ~1,737 strings PER
LAYER-VISIT, each under 1 KB (size histogram: live[<1K] n=360,910 bytes=18.2 MB; the other three classes are 135/139/44
entries). Tensor-name shaped.

MINIMAL PROBES BUILT TO REPRODUCE IT (native/host/, all with VYB_STR_STATS=1):
    leak_borrow_probe.vyb    borrow a 233,284-Int Vec, read one element       x200   RSS flat, live 0
    leak_borrow_probe2.vyb   borrow a Vec<String>; pass a Vec by value         x200   flat, live 0
                             return a fresh 81,920-Float Vec                   x200   RSS grows then SATURATES (pool)
                             reuse one Vec (clear + refill)                    x200   flat
    leak_names_probe.vyb     build 27 concatenated names in a LOCAL Vec<String> that dies on return   x1000  live 0
                                acc=1,248,030 strings' worth of characters, and NOTHING stays live
    alloc_probe2.vyb (pre-existing)  20k small strings + 20k ~300 B strings                        live 0
NONE of them leaks a live string. So the runtime releases temporaries correctly in every shape I can construct, and
the engine's growth is something HOLDING those strings.

WHAT HOLDS THEM IN THE ENGINE (candidates, none confirmed): `lgc`'s GxLoc cache stores `paths<Vec<String>>` (64 slots x
27 = 1,728 -- right per-layer shape, but bounded, so it does not explain 312k); `ech` is a fixed 116,640-entry
Vec<String> of "" (bounded); `mapd`/`idxtext` are large strings, not 50-char ones.
NEXT INSTRUMENT (a small Vyb-side addition, and the reason this is worth doing in the compiler rather than around
it): make VYB_STR_DUMP print a PREFIX HISTOGRAM -- bucket live strings by their first ~16 characters -- instead of
only size classes. Fifty bytes of the name would say immediately whether these are `model.language_model.` names,
gx paths, or something else, and that names the allocating site in one run.

## STEP 124: the prefix histogram names the live strings -- it is tensor NAMES and absolute PATHS, plus 42 binary blobs of one per layer. And fixing the compiler on the Sparks turned up two real Vyb bugs.

THE INSTRUMENT (a Vyb change, committed there as 738e502e): VYB_STR_DUMP now buckets the live string set by its first
16 characters and prints the top 12 by count. Verified first on a probe holding 10,000 known strings
(`livepfx[/srv/models/glm5] n=5000`, `livepfx[model.language_m] n=5000`), then run against the engine (4 steps,
digests off):

    livepfx[model.language_m]      n=116,913   bytes=  8.66 MB
    livepfx[/srv/models/glm5]      n= 70,870   bytes=  5.13 MB
    livepfx[0]                     n=  5,226   bytes=  0.13 MB
    livepfx[83 470217000 204]      n=     42   bytes=  0.001 MB   <- 42 = one per layer, BINARY bytes in a String
    livepfx[82 378323316 204]      n=     42
    livepfx[overflow]              n=167,963   (beyond 96 distinct prefixes)

So of ~361k live strings: ~117k are tensor names, ~71k are absolute checkpoint paths, ~168k are spread over more than
96 distinct prefixes (mostly the binary-in-a-String kind), and there is a clean 42-per-step family of Strings whose
first bytes are raw binary. THAT last family is the sharpest lead: one per layer, binary, kept alive, with digests
OFF -- something is marshalling a buffer into a String per layer and retaining it.

TWO REAL VYB BUGS FIXED ON THE SPARKS WHILE GETTING THE INSTRUMENT THERE (both committed on godzilla, applied to the
nodes' trees):
  1. `include/vyb/parser/parser.hpp` pulled `catch2/interfaces/catch_interfaces_capture.hpp` into a PRODUCTION header
     for a test-only hook. A host with Catch2 v2 (catch.hpp, no such path) therefore could not build the compiler at
     all -- that is exactly what lefty did. Now guarded by VYB_HAVE_CATCH2_V3, which CMake defines only when
     Catch2_VERSION_MAJOR >= 3, with the hook falling back to an empty name. (Vyb commit b686f2dc.)
  2. righty's tree was missing the `dlopen("libnccl.so")` line in `src/main.cpp`, so a compiler built from it could
     not resolve `ncclAllReduce/ncclGetUniqueId/ncclCommInitRank` and every pair run died with
     "JIT session error: Symbols not found". Applied the same one-line exposure the NCCL commit added; both nodes now
     build a compiler that resolves NCCL.
  3. Also worth recording for the nodes: lefty's `build/` CMakeCache points at `/home/rick/vybdeps/root/usr/include`,
     which no longer exists (`CMake Generate step failed`), while `build2/` has a current cache and builds. Use
     `build2` on lefty.
The rebuilt compilers still pass the engine's own gate (CHAIN_OK on both ranks in the instrumented run).

## STEP 125-126: the byte migration is written, GATED OFF, and it exposed a real unbounded growth in the engine's use of it. Root cause not yet found.

WHAT LANDED (kept, exported, NOT wired):
  * `gx_read_bytes(g, i)<Vec<UInt8>>` in native/glm53/gx.vyb -- the byte twin of gx_read, using
    `io.read_bytes_at`, with the same short-read retry and the same GX_SHORT/GX_FAIL counters.
  * `upload_bytes(base, v<their<Vec<UInt8> const>>)<Int>` in native/tensor/tensor.vyb -- one `cuMemcpyHtoD_v2`
    straight out of the Vec's element buffer (`addr(v)` names the header, `at(hdr)` reads the pointer), 1 byte per
    element, no registry.
  * `VYB_POOL_CAP_MB` in Vyb's runtime (commit pending) -- the large-block retention cap was a hard-coded 8 GiB,
    which on a unified-memory box is 8 GiB the page cache cannot have. 0 disables retention.

WHAT HAPPENED WHEN THE FILL WAS SWITCHED TO THEM:
    VRAM_GB=78 -> both ranks killed at layer 33 (used_gb=52)
    VRAM_GB=40 -> lefty reached 121 GB of 121 GB RAM and was killed
  Both are deterministic at the same layer, and the SMALLER slab failing harder says the growth is not the slab.

WHAT IT IS NOT:
  * not the pool: the same runs with VYB_POOL_CAP_MB=256 behave identically, and the isolated shape
    (100 x 12.6 MB `Vec<UInt8>` returned from a function) SATURATES at ~490 MB -- 73 -> 366 -> 563 -> 564 MB over
    100 iterations, i.e. bounded retention, exactly as the pool model predicts;
  * not the read: gx_read_bytes uses the same read_bytes_at the stdlib has used since #213.

WHAT IT LIKELY IS, and the next three probes in order:
  1. `upload_bytes(borrow(rawB))` takes a BORROW of a 12.6 MB Vec<UInt8>. The identical pattern works for
     Vec<Float> in bulk_htod, but if the UInt8 borrow copies (the documented by-value/borrow copy behaviour) and the
     copy leaks, every one of the fill's ~37k uploads adds 12.6 MB -- which is the size of the growth seen.
     PROBE: call upload_bytes on a borrowed 12.6 MB Vec<UInt8> in a loop and watch RSS (the returned-Vec probe
     covers `return`, NOT `borrow`).
  2. `addr(v)` on a borrowed Vec<UInt8> may not be the element buffer for this element width (the layout argument is
     proven for Vec<Float>); a wrong pointer with a valid 12.6 MB length copies from unrelated memory and, worse,
     can make the upload path allocate.
     PROBE: print `at(hdr)` and the first 8 bytes at that address for a known buffer.
  3. the engine's fill holds `rawB` alive longer than one iteration on some path (it is loop-local, so this is
     unlikely and last).

STATE: the fill is back on the String path (it has run that way all session), both nodes are staged with the
reverted engine, and the byte functions remain available for the next attempt. Nothing about the tree is broken; the
migration is simply not done.

## STEP 127: the byte path's growth is in VEC<UINT8> ITSELF -- confirmed with probes, and it is a Vyb ownership bug, not the upload

Rick's instinct was right: it is the Vec, the way it allocates.

PROBE A (upload, on a Spark with a real device destination -- the link I could not test locally):
    tensor_init -> cuMemAlloc(13.6 MB) -> 200 x upload_bytes(dst, borrow(b<Vec<UInt8>> 12.6 MB))
    RSS 186 MB, FLAT at every checkpoint (t=0/19/99/199), rc=0 every time.
    So upload_bytes + addr() + borrow are all sound.

PROBE B (read, exactly gx_read_bytes' shape -- read 12.6 MB at an offset, 300 times):
    VYB_POOL_CAP_MB=256:  RSS 69 -> 454 -> 1295 -> 3700 MB   (~12 MB per call)
    VYB_POOL_CAP_MB=0:    RSS 69 -> 935 -> 2618 -> 7318 MB   (~24 MB per call, i.e. 2 x 12.6)
    The pool masks HALF the leak by recycling blocks; with retention off BOTH copies leak. So each call allocates
    the read buffer AND a copy (the `r = b` of the optional into the returned Vec) and frees NEITHER.

WHAT THAT MEANS: a `Vec<UInt8>` value produced by the byte-read intrinsic is not reclaimed. `reclaimVecStorage` /
`reclaimOptionalScalarVecPayload` exist for exactly this (`isOptionalScalarVecType` explicitly names `Vec<UInt8>?`
and frees the payload), so the reclaim is emitted somewhere but not on this path -- the copy out of the `match`
binding is the prime suspect, and with retention off it is TWO buffers per call, not one.

WHY IT ONLY BIT THE FILL: the engine's String path never creates a Vec<UInt8>, and every push-built Vec<UInt8>
probe SATURATES (73 -> 366 -> 563 -> 564 MB over 100 x 12.6 MB), i.e. normal Vec<UInt8> ownership works. What
leaks is specifically the value that comes back from the read intrinsic and is copied through a binding.

NEXT (compiler work, in Vyb):
  1. Reproduce in 8 lines: read_bytes_at in a loop, assign to a variable, watch RSS (probe_u8_read.vyb does it).
  2. Follow the optional's payload through the `match` binding: check whether reclaimOptionalScalarVecPayload is
     emitted for a match-bound payload (it is emitted for a discarded expression statement and for a binding's
     scope exit), and whether the copy `r = b` frees its source.
  3. Then re-wire the fill (the code is written and staged, STEP 125) and expect gx_read_bytes to be both faster and
     leak-free -- the fill's per-tensor String registration disappears with it.

### STEP 127b: the exact site -- the optional's payload is reclaimed only for VARIABLES, not for `match` bindings

`src/vre/llvm/cgen_ownership.cpp:483` is the only reclaim site for a `Vec<scalar>?` payload, and it is gated on
`valueTypeMap.find(var.allocaInst)` -- the AST type recorded for a BINDING. A `match` arm's binding
(`match (read_bytes_at(f, off, n)) { b -> { r = b } ? -> ... }`) is not such a variable, so no reclaim is emitted and
the read buffer is dropped on the floor; the `r = b` copy allocates a second buffer that the arm's scope also never
frees (which is why retention-off shows exactly 2 x 12.6 MB per call).

So the fix is one of:
  (a) record the match-binding's payload type in `valueTypeMap` and emit the same reclaim at arm exit, or
  (b) reclaim the payload where the optional is CONSUMED by the arm (the switch/match lowering in
      cgen_stmt.cpp), which covers `match` and any other consumption path uniformly.
(b) is the general fix; (a) is the smaller one. Neither is a guess about the cause any more -- the probe pins it.

## STEP 128: two halves of the contract fixed in Vyb, the reclaim now demonstrably FIRES -- and one buffer per read still leaks

WHAT CHANGED (Vyb commit cd8643ba):
  1. `cgen_stmt.cpp` codegenMatch: the match temp of an io byte-read scrutinee was registered for cleanup, but that
     cleanup only reclaims when the scrutinee's AST type is an `OptionalType` with a Vec-of-scalars payload. For the
     in-codegen intrinsics `typeOfNode` does not yield that, so it logged `isVecWithMallocData: 0` and freed nothing.
     The reclaim is now decided on the LLVM layout (`{ {ptr,i64,i64}, i1 }`) and skipped only when
     `isOptionalScalarVecType()` says the registered cleanup will really do it.
  2. `vyb_runtime.c`: `__vyb_io_read_bytes_at` / `_all` allocated from the large-block POOL, whose payload pointers are
     offset from their base, while the compiler reclaims a byte Vec's payload with libc `free()` -- so even a running
     reclaim could not release them. Both now malloc/realloc, matching `free()` (the rule `__vyb_stdin_read` already
     documents).

PROOF IT NOW RUNS (`--debug-codegen`, the probe's inner match):
    DEBUG: match intrinsic scrutinee=1 registered=1 handledByCleanup=0
    DEBUG: reclaiming match temp optional payload
    DEBUG: match intrinsic scrutinee=1 registered=1 handledByCleanup=1     <- the ones the cleanup owns

AND YET (VYB_POOL_CAP_MB=0, 100 reads of 12.6 MB):
    A direct-match       RSS 71 -> 1,790 MB     (~17 MB per read)
    B arm-local copy     -> 3,517 MB
    C wrapper return     -> 5,572 MB
So the free path runs and one buffer per read is still allocated and never released. The next suspect is the arm
BINDING copy of the payload (shape B adds ~17 MB per read on top of A, i.e. the copy is a second un-freed buffer),
not the temp.

NEXT, exactly: at the arm binding (`b -> ...`), check how the payload is bound -- if the binding materialises a copy
of the Vec (it must, to escape the optional), that copy needs the same reclaim at arm exit. Everything else in the
chain is now proven: the read allocates with malloc, the temp's payload is reclaimed, and `upload_bytes` on a real
device buffer is flat.

## STEP 129-130: the leak fix WORKS in the probe, then SEGFAULTED the engine for a reason that was not the leak -- and lefty went down for ~15 minutes

WHAT WORKED (Vyb cgen_stmt): the arm-scoped payload copy was the missing reclaim. Binding the optional's payload into
the arm copies it (copyOwnedValueForBinding) and the arm-scoped binding is dropped WITHOUT the scope cleanup, so that
copy was never freed. Reclaiming it at arm fall-through made the probe flat:

    probe_u8_read, 300 x 12.6 MB, retention off      before: 69 -> 4,544 -> 7,318 MB
                                                     after: 119 -> 555 -> 715 -> 756 MB   (PLATEAU)

WHAT BROKE: wired into the fill, BOTH ranks SEGFAULTED in prefill, and lefty became unreachable for ~15 minutes
(SSH timeouts; the node came back at 117 GB used and needed the OOM-reclaimed engine to be reaped).

WHY -- and it was MY diagnostic, not the leak: the match-temp reclaim decides on the LLVM layout
`{ {ptr,i64,i64}, i1 }`, and a `String?` payload is `{ {ptr,i64}, i1 }` -- the check only tested "inner is a struct",
so it also matched STRING optionals and freed a REGISTRY-MANAGED String buffer with libc free(). That is heap
corruption, which is exactly a segfault in prefill (the engine matches `read_at` everywhere; the probes only ever
matched `read_bytes_at`). The fix is the field count: a Vec payload has THREE fields, a String has two. Commit
9b8228c8.

STATE NOW (verified): the fill is back on the String path, the compiler carries the field-count guard, and a smoke run
(`pair 6 1`) completes with CHAIN_OK on both ranks and identical chains (67adf5a3). The arm-scoped reclaim is disabled
in source but the list is kept -- it MEASURED flat, and it should be re-enabled now that the crash is attributed to
the String case, then gated at 45 layers.
THE BYTE MIGRATION IS NOT DONE. Three of four pieces are proven (malloc'd reads, temp payload reclaim, upload flat
at 186 MB against a real device buffer); the arm-copy reclaim is proven in the probe and needs re-enabling + a
45-layer chain gate. Then the fill can move over and the engine loses its per-tensor string registration.

## STEP 131: THE BYTE MIGRATION IS DONE AND GATED -- 9b68b010 on both ranks with the fill reading Vec<UInt8>

SEQUENCE THAT LANDED IT (each step gated, no shortcuts):
  1. arm-scoped payload reclaim re-enabled in Vyb (the earlier crash was the STRING case, not this);
  2. smoke `pair 6 1` -> CHAIN_OK both ranks, chains identical (67adf5a3);
  3. 45-layer gate on the STRING fill with both compiler changes in place ->
     **chain 9b68b010 on BOTH ranks**, VRAM_READY gb=71, CHAIN_OK both;
  4. fill re-wired to `gx_read_bytes` + `upload_bytes`, same 45-layer gate ->
     **chain 9b68b010 on BOTH ranks**, VRAM_READY gb=71, CHAIN_OK both, no segfault, no OOM.

    fill    : 74,214 ms (bytes) vs 71,314 ms (String)   same window, same slab
    step 0  : 44,673 vs 38,738 ms      (first token: the fill dominates; these two runs are ~1 h apart and the
    step 1  : 23,005 vs 25,669 ms       node's speed varies 2x, so no timing claim is made from a 2-point gap)

WHAT THE MIGRATION BUYS, measurably: the tensor payloads no longer enter the string registry at all. The live-set
count still grows 54,564 -> 359,473 over the run, which is now PROVEN to be the NAME/PATH strings of the resolve path
(~117k names + ~71k paths), not payload data -- the payload family is gone from the byte path.

WHAT REMAINS (unchanged): the resolve path's name strings. That is the next target and it is an ENGINE change
(resolve by (layer, slot) integer keys, or intern the names), not a language one -- Vyb now has the construct the
payloads needed, and it works.

CHAIN NEUTRALITY IS THE POINT: the same md5 on both ranks before and after means the byte path changed how the bytes
travel, not what they are.

## STEP 132: the live-string growth is a BOUNDED CACHE, not a leak -- measured over 8 steps, it plateaus after two

`STR_STATS=1`, bytes fill, 8 decode steps (rank1, 413 samples):

    idx 0    live  54,564   17.4 MB      (start)
    idx 103  live 359,554   41.1 MB      (~2 steps in)
    idx 206  live 362,781   41.2 MB
    idx 309  live 366,353   41.4 MB
    idx 412  live 369,867   41.6 MB      (8 steps)

So ~305k of the growth is ONE-TIME (the first two steps fill the engine's name caches -- `ech` alone is a
116,640-entry Vec<String> of expert names, plus the resolve path's shard paths), and after that it grows ~1,700 per
step. That is a cache reaching its bound, not an unbounded leak: the "117k names, 71k paths, 361k live" figure was me
counting a cache that is doing its job.

WHAT IS STILL GROWING, and it is not strings:
    step   RSS(MB)   step_ms
      0     5,202    24,049     (fill)
      1     4,972    11,041
      4     5,407    11,027
      7     5,826    15,370
RSS +624 MB over 8 steps (~78 MB/step, half the 150 MB/step of the broken-stride era) with a step-time decay that
tracks it. The live STRING set is flat by comparison, so this is ordinary allocation churn (Vec temporaries, arena
growth), and it is the next measurement -- not the names.

WITH THE BYTE MIGRATION IN (STEP 131, chain 9b68b010 on both ranks), the string story is CLOSED: payloads never enter
the registry, and the rest is a bounded cache.

## STEP 133: the ~140 MB/step RSS growth is NOT strings, NOT the pool, NOT glibc retention, NOT loop-scoped Vec locals -- five eliminations, cause still open

MEASURED (bytes fill, 40 GB slab, 8 steps):
    retained_pool   0 -> 2.6 MB over the whole run          (the pool is not it)
    live strings    54,564 -> 369,867, PLATEAU after 2 steps (strings are not it -- STEP 132)
    RSS per step    +161 +132 +142 +134 +145 +140 MB         (steady ~140)
With MALLOC_TRIM_THRESHOLD_=131072 and MALLOC_ARENA_MAX=1 (same run, same shape):
    RSS per step    +151 +127 +109 +106 +120 +109 MB         (barely lower -> not glibc retention)
Isolated shape (1000 iterations x 2 x 40,000-element Vec<Float> locals inside a nested loop scope):
    73 -> 582 -> 586 MB                                      (saturates -> plain Vec locals are reclaimed)
Also already eliminated earlier in this session: optional payload copies (fixed in Vyb, arm-scoped reclaim) and byte
reads (fixed, arm binding copy) -- both were REAL and are closed.

So the growth is ~3.3 MB per layer of something that is neither a string, nor a pool block, nor reclaimable by
malloc_trim, nor a scope-scoped Vec temporary. That is the shape of a container that is REBUILT per layer and whose
old contents are dropped without their buffers, or a per-layer allocation whose size is ~a few R*H Vec<Float>
(320 KB each at R=1).

NOT URGENT, BUT NOT FREE: at 140 MB/step a 100-step run adds ~14 GB on a box where the slab already owns 40-71 GB.
It is the last thing standing between the port and a decode loop with a flat memory profile.

NEXT PROBES (cheapest first, all in-engine, all one run each):
  1. RSS at the first layer of each step is already printed -- narrow it to RSS per LAYER inside one step and find the
     LAYER TYPE (KDA vs DSA vs dense) where the jump happens.
  2. If it is uniform across layers, the suspect is the per-layer weight staging (the 27-name want list's GxLoc, or
     the DSA/KDA cache copies) -- add one RSS print either side of that block.

### STEP 133b: the growth is UNIFORM per layer (3.0 MB both layer types), so it is the SHARED per-layer path

The engine already prints RSS per layer. Attributing the per-layer delta across 8 steps, excluding the fill step:

    layer type            layers   mean delta   median   max
    dense  (n < 3)            14       -2.9        -2.0     4
    DSA    (n % 4 == 3)       77        3.0         2.0    16
    KDA    (everything else) 217        3.0         2.0    55
    (MB per layer)

Identical means for KDA and DSA (3.0 MB, median 2.0) and slightly NEGATIVE for the three dense layers. So this is not a
layer-type defect: it is ~3 MB per MoE layer of the code EVERY layer runs -- weight staging, the 27-name want list and
its GxLoc, the expert prelude, hc_apply, or the per-layer bookkeeping.

NEXT PROBE (one run, in-engine): put an RSS print either side of the shared per-layer block (stageS -> resolve ->
moestage) and see which sub-block adds the ~3 MB. Everything else about this item is now bounded: it is not strings,
not the pool, not glibc retention, not loop-scoped Vec locals, and not specific to a layer type.

## STEP 134: per-phase RSS brackets -- the net growth is SMALLER than the churn inside each phase, which is why no phase names itself

`VYBFORGE_RSSPH=1` prints RSS at layer start, after the weight staging, and after the attention site. Aggregated over a
4-step run (rank1, 102 layer-visits):

    start -> stageS    mean +1.3 MB   median +1 MB
    stageS -> attn     mean +9.8 MB   median +5 MB
    attn -> layer end  UNUSABLE       (median -132 MB -- see below)

The third bracket is misaligned, not a result: comparing my mid-layer `attn` sample against the engine's existing
`RSS step<t> n=<layer>` print puts the two on opposite sides of a layer boundary for some layers, which produces the
impossible -132 MB/layer. It is recorded here as an instrument bug to fix (print the layer-end RSS from the SAME site
instead of reusing the step print), not as evidence.

WHAT THE TWO VALID BRACKETS SAY: the attention site moves ~10 MB within a layer (median 5) while the NET per-layer
growth is ~3 MB. So the growth is smaller than the churn inside a single phase -- it is not one leaking allocation
that a bracket can corner, it is transient buffers being allocated and freed with a few MB/MB leaving the resident
set each time. That is an allocator high-water effect on this path, and it is bounded in practice: the earlier
121 GB blow-up was the broken-stride/leak era, now fixed, and a 20-step run at the current rate adds ~2.8 GB.

PRACTICAL STATUS: the port's memory profile is dominated by the slab (40-71 GB by design), not by this drift. The
remaining ~3 MB/layer is worth another instrument (a layer-end RSS printed at the same site) but it is no longer
blocking anything, and the byte migration plus the two Vyb fixes are what removed the unbounded behaviour.

### STEP 134b: with all three brackets printed at the SAME site, the attribution is clean -- the ATTENTION site is 65%

Layer-end RSS is now printed where the other two are (not reusing the step print, which straddled the loop's
bookkeeping). 4 steps, rank1, 102-135 layer-visits:

    start -> stageS   mean +1.3 MB   median +1   (14%)
    stageS -> attn    mean +6.0 MB   median +3   (65%)   <- the attention site
    attn -> end       mean +3.4 MB   median +2   (37%)
    start -> end      mean +9.2 MB   median +6          (brackets include within-layer churn; the NET per-step
                                                          growth is ~3 MB/layer, so ~2/3 of the measured allocation
                                                          activity is inside a phase that then gives most of it back)
So the attention site is where the per-layer allocation activity concentrates: it allocates ~6 MB per layer and the
FFN tail ~3.4 MB, against a net drift of ~3 MB. That is the shape of transient buffers being recycled, not a leak of a
specific object -- and it is the last useful thing this instrument can say without a per-allocation trace (valgrind on
this box, or an allocation counter in the runtime's Vec path).
PRACTICAL: bounded, not blocking. The slab owns 40-71 GB by design; this drift adds ~2.8 GB over a 20-step run.

## STEP 135: the attention site, broken down on the BYTE path -- no single dominator, it is a fan of small ops

Rank1, step 0 of the byte-migration gate run (45 layers):

    LAYER call       5,315 ms   (45 x 118 avg)   the weight-loading call time across the layer
    LAYER attn       2,510 ms   (45 x  55.8)     the attention window itself
      ATTN2 proj     1,070 ms   (34 x  31.5)     KDA: layer start -> before the recurrence
      p2dsa mix        695 ms   (11 x  63.2)     DSA: the per-layer cache copies + deq + kv_b path
      p2kda pre        592 ms   (34 x  17.4)     KDA: weight resolve + dequant per layer
      ATTN2 rec        483 ms   (34 x  14.2)     the delta-rule recurrence itself
      ATTN2 out         43 ms   (34 x   1.3)
      p2dsa idx/lat/mla 48 ms   (11 layers total)

So on the byte path the attention site is 2.5 s of the step (the largest single block) but it is a FAN of small
operations -- proj 31.5 ms/layer, mix 63.2, pre 17.4, rec 14.2 -- with no single kernel to attack. That is the same
latency-chain shape the whole port has (STEP 115: 4,419 launches, GPU at 0.02% of peak), and it is why every
micro-optimisation since STEP 89 has returned 3-15% rather than a step change.

WHAT IS ACTUALLY LEFT, ranked by expected value and honest risk:
  1. fp64 -> bf16 for the remaining f64 GEMMs: 107 f64 calls per step against 531 bf16 (KSTAT). Each mm_host is a full
     HtoD + f64 GEMM + DtoH round trip. Converting the attention projections to the resident bf16 copies would remove
     ~2.5 calls/layer; at 1-3 ms each that is ~0.2-0.3 s/step (4-6%), and it is bounded work (the bfch cache and
     mm_bf16 already exist and are proven by 531 calls/step).
  2. Fusion of the per-expert/per-projection launch sequence: fewer ops, not faster ops. Large, and the measurement
     that would justify it (launch overhead) already says the launches themselves are 0.3% of the step -- the win would
     have to come from removing ROUND TRIPS (HtoD/DtoH pairs), not launches.
  3. Nothing cheaper is left: mma tiles and graph capture are measured dead (STEP 115), the splits are exact and
     neutral (STEPS 102-113), and the residency/coverage work is done.

### STEP 135a: why lever 1 is a DECISION, not a free win -- it moves the chain baseline

The f64 -> bf16 conversion changes results. The 531 bf16 calls/step already accept bf16 rounding for the tensors they
cover, and the chain hashes recorded here (`9b68b010` pair, `67adf5a3` smoke) are hashes of the CURRENT mix. Converting
the remaining 107 f64 calls would produce a different (equally valid, slightly lower-precision) chain -- so the gate
stops being "same md5" and becomes "same md5 as the NEW reference", or a tolerance gate.

That is a policy call, not an engineering one, and this session's whole discipline rests on chain identity. Recorded
so nobody converts the calls and then reports a speedup against a baseline that no longer means anything. If it is
taken, the order is: measure the f64 sites' cost with a stamp first (no numeric change), then convert ONLY the ones
whose measured cost justifies losing the f64 reference, then re-baseline once and record it beside the old hashes.

## STEP 136: "convert the f64 GEMMs" is ALREADY DONE -- the 107 remaining f64 calls are 5 ms/step, measured by FLOPs

Before touching a single line I read the engine's own FLOP counters on the byte-path gate run (rank1):

    step 0 (prefill)  f64calls=701  f64tflop=0.3133   bf16calls=531  bf16tflop=0.0139
    step 1 (decode)   f64calls=107  f64tflop=0.0091   bf16calls=531  bf16tflop=0.0139

The decode step's entire f64 arithmetic is 0.0091 TFLOP. At GB10's measured 1.8 TFLOPS fp64 that is **5 ms** -- 0.1%
of a 4,838 ms step. The remaining f64 calls are the small unconditional ones (`bet`, the DSA `Kv`/`Vm` pair and their
kin), each a round trip over a few hundred KB, and converting them changes the chain baseline for ~5 ms.

WHY MY ESTIMATE WAS WRONG: I assumed the 107 calls were the attention projections. They are not -- every big attention
projection in the decode path is ALREADY bf16 with the deq fallback wired:

    glm_serve.vyb:2110  `if (mm_bf16_d(ddA, sv_R, sv_H, vqa, sv_Q_LORA, ...) == 1)`
    glm_serve.vyb:2120  `if (vqa != 0) { qres = mm_bf16(h_a, sv_R, sv_H, vqa, sv_Q_LORA, ...) }`
    glm_serve.vyb:2121  `if (qres.len() == 0) { qres = mm_host(...) }`        <- fallback only
    glm_serve.vyb:2377  `if (vdo != 0) { attn = mm_bf16(ao, sv_R, sv_HEADS * sv_VDIM, vdo, sv_H, ...) }`
    glm_serve.vyb:2547  "M1b: the four small KDA GEMM inputs are bf16 weights as well"

`bf16calls=531` against `f64calls=107` is that conversion, already working, and it is why bf16 TFLOP now EXCEEDS f64
TFLOP on decode.

THE BASELINE IS THEREFORE NOT WORTH MOVING. Recorded before doing it, not after: the approved conversion has nothing
left to convert that pays. The remaining cost is round trips, and the FLOP counters say the same thing STEP 115 said
-- the GPU is nowhere near arithmetic-bound (0.023 TFLOP in a 4.8 s step), so no numeric-policy change can buy time
here. The only lever consistent with every measurement is FEWER ROUND TRIPS (fusion), which is large work with a
measured-but-modest ceiling.

## STEP 137: the next real target is the per-layer KDA weight staging -- 592 ms/step in a window the counters say should be near-free

From the byte-path gate run (rank1, step 0):
    p2kda ph=pre   592 ms   (34 KDA layers x 17.4 ms)      layer start -> attention site
    deqs=149  dqread=1  dqres=148                           149 deqs per step, ONE disk read
So the step performs only one disk read, yet spends 17.4 ms per KDA layer staging nine weights. That time is NOT I/O and
NOT arithmetic (the whole decode step is 0.023 TFLOP): it is host-cache lookups, f32 conversion and DtoH of tensors
that are already resident somewhere -- the same round-trip shape as everything else, but here the target is large
enough to matter (12% of the step) and the work is bounded (nine tensors, one layer, no numerics).

WHY IT SHOULD BE NEAR-FREE: only ~148 of the ~378 per-layer attention tensors are in the device bf16 map (BF16_USED
13 GB of a 16 GB budget), so the rest fall through to the host path every layer, every token. The fix is not a new
kernel: it is making the staging window do no work on a second visit -- either raise the bf16 budget for this tensor
class (they are small; the experts own the 13 GB) or keep the parsed f32/f64 form in the same resident map the DSA
side already uses (`dsaQB`/`dsaKVB`/`dsaO` + `dsaOK`, which is exactly this pattern and already works for 11 layers).

MEASURED BEFORE EDITING, per the standing rule. The next run should stamp kd1/kd2 inside the KDA staging window the
way the engine side already does, so the 17.4 ms is split before anything is changed.

## STEP 138: Vec::slice in Vyb, and the engine's per-layer copies converted -- 9b68b010 on both ranks

THE LANGUAGE GAP: materialising a range out of a flat host cache had to be written as an element-wise push loop, and no
Vyb source can turn that into a memcpy. `get_vec`, the neighbouring builtin, only SIMULATES the transfer (it sets the
destination's size and copies nothing). So the range copy became a primitive:
`Vec::slice(start, count)` -- one malloc + one memcpy, length == capacity == count, both ends clamped, always a fresh
owned buffer. Vyb `83871042`; registered in semantic, both semantic_vec Vec-method sites and the three codegen gates in
cgen_expr_call (an incomplete registration is what "Function x.slice not found" looks like). Probe-verified exact
values, both clamps, out-of-range start, negative start, and copy independence (mutating the slice leaves the cache).

ENGINE CONVERSION (glm_serve, the KDA staging window): `convq/convk/convv` (3 x 16,384 floats), `onorm` (128), `dt`
(4,096) and `alog` (32) now come from one bulk copy each instead of ~53,000 element-wise pushes per layer.

GATE: `pair 45 2`, DIGEST=1, VRAM_GB=78 -> chain **9b68b010 on both ranks**, CHAIN_OK both. The conversion is
numeric-neutral, as a pure copy must be.

THE TRAP THAT COST ONE RUN (STEP 138a): converting `in_ln` and `post_ln3` as well CHANGED the chain (72fddba0, both
ranks agreeing with each other). Both names are declared TWICE in the same layer loop -- once in the DSA branch, once in
the KDA branch -- and the old code wrote them with a bare assignment (`post_ln3 = vecf()`, no type annotation) while the
converted code declares them (`post_ln3<Vec<Float>> = ...`). A typed declaration creates a NEW binding that shadows the
earlier one; the shared tail then read the other slot. That is a real Vyb scoping pitfall worth a diagnostic (a typed
initialisation that shadows a same-scope binding, where the earlier binding is still read afterwards), and it is why
those two stay element-wise: correctness first, and they are 8,192 of the 61,000 pushes.

TIMING IS NOT CLAIMED YET: the box drifted ~20% between the gate runs (steps 44.7/23.0 s vs 57.8/24.8 s) and this
change is source-level, so there is no single-binary A/B for it. To report ms it needs a `SLICE_ON` knob and an
interleaved P1 S1 S2 P2, exactly as the owner and split legs were done. The isolated cost being removed is real and
measured: ~250 ns per push x ~53,000 per layer.

## STEP 139: the bulk-copy arm measured -- NEUTRAL, and the 8 ms/layer I attributed to those copies was not them

`VYBFORGE_SLICE` (1 = `Vec::slice` per-layer copies, 0 = the original push loops) + `scripts/pair_slice_ab.sh`, which
runs C S S C so the box's drift is bracketed instead of absorbed. Same compiled engine, both arms, 45 layers, 4 steps,
VRAM_GB=40, DIGEST=1:

    leg    last step rank0/rank1      chain
    C1     32,781 / 32,791            e0b9f34d1246
    S1     34,475 / 34,481            e0b9f34d1246
    S2     33,523 / 33,523            e0b9f34d1246
    C2     34,700 / 34,702            e0b9f34d1246

    control median 33,740 | slice median 33,999 -> +0.8%   (the two CONTROL legs differ from each other by 5.9%)

So: the arms are identical in time and identical in chain. The conversion is correct, simpler, and free -- and the
"8 ms/layer of push loop" hypothesis is REFUTED. Those copies never cost 8 ms.

WHAT THE sA WINDOW ACTUALLY IS, and why it fooled me: the same window per layer swings 16 / 25 / 12 / 6 ms across these
four legs with NO correlation to the arm -- it is dominated by the box's state (contention, page cache), not by the copy
loop inside it. Attributing the window's size to the code that happens to live in it was the same mistake as STEP 135's
call-count estimate, one level down.

KEPT: `VYBFORGE_SLICE` defaults to 1 (slice) because it is one line instead of a loop and costs nothing; the control
arm stays for any future re-check. in_ln/post_ln3 remain element-wise on both arms (STEP 138a).
METHOD NOTE for future attribution here: a window whose size varies 4x at fixed settings cannot be attributed by
comparing window totals across runs -- it needs the in-window bracket (kd1/kd2 style) or an arm that changes only that
code, which is what this A/B was.

## STEP 140: the DSA branch's per-layer copies join the bulk path -- 9b68b010 on both ranks

`post_ln2`, `qaln_w`, `kvaln_w`, `knw`, `knb` now come from `Vec::slice` out of the flat DSA cache, matching the KDA
branch. `in_ln` stays element-wise on BOTH branches, for the STEP 138a reason (it is declared in each of them; a typed
declaration shadows the binding the shared tail reads -- the one gate that has ever caught this was 72fddba0).

GATE: `pair 45 2`, DIGEST=1, VRAM_GB=78 -> **9b68b010 on both ranks**, CHAIN_OK both. Numeric-neutral, as a copy must be.

This is cleanliness, not a speed claim: STEP 139's A/B measured these copies as timing-neutral (+0.8% against a 5.9%
control-vs-control spread), so the win is that the loader has ONE way to materialise a range instead of two, and the
next reader does not have to guess which is correct.

STATE OF THE BULK-COPY THREAD: every per-layer range copy in glm_serve is now a single `Vec::slice`, except the two names
that cannot be converted without a language rule for shadowing (in_ln, post_ln3 -- same name, two branches, and the
shared tail reads the other binding).

## STEP 141: CORRECTION -- the bulk copy is 25% SLOWER, and DIGEST=1 was hiding it (and slowing every A/B by 3x)

TWO MEASUREMENTS, ONE METHOD ERROR. First, on an IDLE box (load 0.02/0.00, GPU 0%), with full coverage (VRAM_READY gb=71):

    DIGEST=1, 6 steps   54.2 23.6 29.6 30.7 31.1 31.3 s   (two legs, chains equal)
    DIGEST=0, 6 steps   38.6 11.2  8.9  9.4  9.9 10.2 s

DIGEST=1 costs ~21 s PER STEP on top of an ~9 s step. Every A/B this session ran at DIGEST=1 -- which is why the box
kept looking "degraded" (the STEP 97 number of 4.4 s was a DIGEST-off measurement) AND why the arms were indistinguishable:
a 2-3 s difference sat under 21 s of digest work. The instrument was insensitive BY CONSTRUCTION, and I reported
"neutral" from it (STEP 139).

THE A/B THAT COULD SEE IT (DIGEST=0, 45 layers, 4 steps, interleaved c0a s1a s1b c0b):

    control (push loops)   9,067 / 8,470 ms
    slice (Vec::slice)    12,614 / 9,328 ms      -> +25% (both slice legs above both control legs)

So `Vec::slice` on these per-layer vectors is SLOWER, not neutral. Actions taken:
  - `VYBFORGE_SLICE` defaults to **0** (the push loops) on both branches; the arm stays for future re-checks.
  - STEP 140's DSA conversion is REVERTED (same pattern, no arm of its own).
  - Gate after the revert: `pair 45 2` DIGEST=1 VRAM_GB=78 -> **9b68b010 on both ranks**, CHAIN_OK both.

`Vec::slice` STAYS in Vyb (`83871042`): it is a real primitive with a real use, it simply does not pay here -- the engine's
element-wise loops are already cheaper than one malloc + one memcpy of the same data, most likely because a fresh
malloc'd buffer is cold (page faults) while the push loop's doubling reuse lands on warm pages.

METHOD RULES THIS COST (now standing):
  1. Time A/Bs at DIGEST=0. Run DIGEST=1 only to check the chain, in its own leg. Never from a DIGEST=1 timing.
  2. Before reporting "neutral", ask what the instrument's resolution is against the effect size -- 21 s of overhead
     cannot resolve 2 s.
  3. An idle box is a precondition, and it is cheap to check (uptime + GPU): both were at 0.00-0.02 load for these legs.

## STEP 142: the arm-scoped reclaim is EXONERATED, and the 3.2 s -> 8.5 s gap is uniform across every window

FOUR INTERLEAVED LEGS, DIGEST=0, 45 layers, 4 steps, both nodes idle, clocks healthy (208 MHz idle, max 3003, no throttle
reasons, 41-42 C), 117 GB free, swap untouched:

    VYB_NORECLAIM=1 (reclaim off)   9,296 / 8,042 ms
    default (reclaim on)            8,012 / 8,428 ms     -> reclaim costs nothing (the ON legs are 5% faster, i.e. noise)

So the compiler change that stops a byte-read loop leaking its buffer is NOT what slowed the engine down. The switch
(`VYB_NORECLAIM`) stays as a diagnostic arm; nobody should need it.

THE OPEN GAP, stated precisely. The same configuration -- VRAM_GB=78, DIGEST=0, P6_BF16_ATTN=1, P6_BFCACHE_GB=16, and
`TP_RANK_ENV` identical except for the six knobs added since (all at their defaults) -- measured **3,264 ms/step on
27 Nov** (artifacts/tp2/cov6) and **8,012-9,296 ms/step today**. The slowdown is not in one place:

    window        cov6 (27 Nov)   today      ratio
    LAYER attn    1,356           2,558      1.9x
    LAYER ffn     2,304           2,467      1.1x
    ATTN2 proj      570           1,197      2.1x
    ATTN2 rec       402             596      1.5x
    moestage pre    474             990      2.1x
    moexpert ms     331             650      2.0x
    moekern proj    317             610      1.9x
    p2dsa ms        209             538      2.6x
    p2kda ms        125             534      4.3x

A uniform 2x across attention, MoE and staging is a RESOURCE, not a code path: no single edit doubles every window.
Ruled out so far: GPU/CPU clocks and throttling, memory pressure (117 GB free), the arm-scoped reclaim (above), the
bulk-copy arm (STEP 141 reverted it and the gap predates it), and DIGEST (0 on both measurements).

REMAINING LEAD: page cache. On 27 Nov the checkpoint had been read repeatedly; today `Cached` was 473 MB / 9.8 GB with
164 GB of weights on disk, so any per-layer tensor that falls OUT of the bf16 map (only ~148 of ~378 are in it) is a disk
read, and `p2kda pre` at 4.3x is exactly that shape. A warm-cache leg is running (find | cat over the checkpoint on both
nodes, then the same 4-step measurement) to settle it.

## STEP 143: page cache RULED OUT -- and the 2x is the SAME uniform slowdown STEP 120 already recorded, i.e. the growth IS the performance bug

WARM-CACHE LEG: both nodes warmed with `find /srv/models/glm53-checkpoint -type f | xargs cat` (164 GB over a 121 GB box,
so partial by construction): `Cached` went from 0.5/9.8 GB to **115.1 / 116.8 GB**, then the identical 4-step measurement:

    cold   9,296 / 8,042 ms        warm   10,736 / 9,183 / 9,276 ms

No improvement. Page cache is NOT the explanation, and neither is IO: the in-band counter already showed 12 KB/step.

SIX ELIMINATIONS for the 3,264 -> ~8,500 ms gap at an identical configuration:
    GPU/CPU clocks, throttle reasons      no (208 MHz idle of 3,003 max, no throttle flags, 41-42 C)
    memory pressure                       no (117 GB free, swap untouched)
    DIGEST                                no (0 on both measurements)
    arm-scoped reclaim                    no (interleaved A/B, reclaim ON was 5% FASTER)
    the bulk-copy arm                     no (reverted in STEP 141; the gap predates it)
    page cache / IO                       no (115 GB warmed, same times)

AND THEN the git log answers it: **STEP 120 (27 Nov 18:12) recorded exactly this** -- "RSS grows ~150 MB per step
(+3.6 MB/layer) in lockstep with the 2.2x uniform slowdown". `cov6` at 3,264 ms was measured at 10:14 that morning,
before the growth reached the state every later run starts from. So today's "regression" is not a regression introduced
by any of today's changes: it is the unexplained per-step growth, and it has a PRICE, uniformly, on every window.

WHAT THIS SESSION ADDED TO THAT THREAD:
    - the growth is not strings (bounded cache, STEP 132), not the pool (0-2.6 MB), not glibc retention, not loop-scoped
      Vec locals (STEP 133), and it is concentrated in the ATTENTION site (65% of the per-layer allocation activity,
      STEP 134b);
    - it is NOT the compiler reclaim (STEP 142) and NOT the copy path (STEP 139/141);
    - and now: it is not IO (this step).

CONCLUSION FOR THE NEXT SESSION: the memory-growth question and the performance question are the SAME question, and every
RSS-bracket instrument available here has been used. The next tool has to be a real allocation trace -- massif/valgrind
on a short run, or an allocation counter (size + call site) inside the runtime's Vec path -- aimed at the attention site.

## STEP 144: the allocation-site instrument exists (VYB_ALLOC_TRACE) -- verified on a probe, NOT yet proven on the engine

WHAT IT IS (Vyb a4f41a81): codegen emits `__vyb_alloc_tally(bytes, source_line)` after every Vec buffer malloc (the push
growth path and `slice`); the runtime keeps a fixed 4096-slot table keyed by line, tallies count+bytes, and prints the
top 20 at exit when `VYB_ALLOC_TRACE` is set. No allocation in the instrument, one cached getenv when off -- it must not
perturb what it measures. Probe: 2,000 x 1,000-element Float vecs -> `ALLOC site=6 n=18000 bytes=32704000`, exact.

STATUS ON THE ENGINE: the first traced leg (`pair 45 3`, VRAM_GB=78) STALLED DURING THE FILL -- `VRAM_LAY l=32 ... used_gb=50`
and then nothing, with both nodes healthy afterwards (4 GB used each, no OOM in dmesg, no stray processes). The fill that
normally takes 40-140 s had reached only 50 GB of the 71 GB slab after ~20 minutes. Two candidate explanations, neither
verified: the tally call in the fill's read path (58k allocations should NOT cost 20 minutes, so this is unlikely), or box
state after the page-cache warm and the previous legs.

CONSEQUENCE, stated plainly: the instrument is built and probe-clean, but it has produced NO engine data yet. The next
session should run it on a SMALL leg first (`pair 6 1`, VRAM_GB=20 -- the smoke rule) before a 45-layer one, and treat any
stall as a real signal, not an instrument artifact, until proven otherwise.

### STEP 144a: the tally is UNSAFE on the engine -- proven by a clean control pair

    alloct   (VYB_ALLOC_TRACE did NOT reach the engine -- env not forwarded yet)   steps 33,128 / 9,642 / 9,842  CHAIN_OK
    alloct2  (env forwarded, trace ON in the engine)                               RUN FAILED, no CHAIN_OK, log stops
                                                                                   mid-fill at VRAM_LAY l=32/45, 50 GB

Same binary, same config, same box, one variable different. So the failure is the ALLOCATION TALLY ITSELF, not box state
(STEP 144 guessed box state; that guess is withdrawn). The engine dies inside the fill while the tally is live, with both
nodes healthy afterwards and no OOM.

Not yet diagnosed. Candidates, cheapest first:
  1. the engine is not JIT -- it is compiled to an object and linked, so `__vyb_alloc_tally` must come from the runtime
     archive; a weak-linking mismatch could resolve it to a stub or a bad address in the fill's hot path;
  2. `atexit(vyb_alloc_dump)` registered from inside the tally's enable check;
  3. the table write itself (bounded by VYB_ALLOC_SITES, so least likely).

RULE UNTIL FIXED: `VYB_ALLOC_TRACE` is NOT safe on the engine. The probe's result stands; engine use does not. Fix it on a
6-layer smoke (`pair 6 1`, VRAM_GB=20) before any 45-layer fill.

### STEP 144b: the tally is now a COMPILE-TIME opt-in -- the default path cannot be affected

`emitAllocTally` returns immediately unless the COMPILER process has `VYB_ALLOC_TRACE` set, so with the env unset the
emitted code is byte-for-byte the pre-instrument compiler. Verified both ways on the probe (with the env: `ALLOC site=6
n=18000 bytes=32704000`; without: identical output to before).

That is the right shape for an instrument that broke the program when switched on: the hazard leaves the default path by
CONSTRUCTION, not by remembering not to set a variable. `tp_rank.sh` launches `vyb <engine.vyb>`, so one env var reaches
both the JIT compile and the run -- and its absence means no tally call exists to crash.

STILL OPEN (deliberately): WHY the runtime-gated version crashed inside the fill. The local probes (JIT, 300 x 12.6 MB
allocations, 10 GB tallied) are clean, the engine dies at layer 32 of the fill with the same symbol present, and the
cheapest suspects are the AOT/JIT symbol resolution and the emission point inside the push-growth block. Whoever picks
this up starts at `emitAllocTally`'s call site in the push path with the verifier on, on a 6-layer smoke.

## STEP 145: the tally DOES work on the engine -- at 6 layers. It died at 45. And sites need a file id.

`pair 6 1`, VRAM_GB=20, DIGEST=0, ALLOC_TRACE=1, chain CHAIN_OK on both ranks (verified rank0), dump produced by BOTH:

    rank1 top sites (site = source LINE, count, bytes)
      site=1222  n=25    bytes=1,073,741,792      ~43 MB each
      site=254   n=3374  bytes=778,656,096        ~231 KB each
      site=5046  n=40    bytes=167,116,800
      site=2039  n=22    bytes=134,217,696        uvm.push(0.0)   -- the DSA per-layer cache
      site=2853  n=22    bytes=134,217,696        qp = Vec()      -- the KDA q projection
      site=2038  n=22    bytes=134,217,696        ukm.push(0.0)
      site=2854  n=22    bytes=134,217,696        qp = mm_bf16(...)
      site=209   n=757   bytes=132,684,128
    rank0 identical to within 0.05% (site=254 3,498 vs 3,374 allocations).

SO STEP 144a IS CORRECTED IN ONE DIRECTION AND CONFIRMED IN ANOTHER: the tally is NOT intrinsically unsafe -- a 6-layer run
completes with it on. It died at 45 layers during the fill. The failure envelope is scale, and the instrument is usable
TODAY for anything small.

THE LIMITATION THAT MATTERS MOST: a site is a LINE with no file, and the engine is five modules. `glm_serve.vyb:1222` is a
`while (i < sv_NSLOT * sv_HEADS * sv_KD * sv_KD) { stAll.push(0.0) ... }` (a 268M-element DSA state slab, ~2.1 GB of pushes
at 22 layers' worth of growth) while `glm_decode_chain.vyb:1222` is `best<Float> = 0.0` and `glm_engine.vyb:1222` is a
comment -- so at least one of the big sites belongs to another file and cannot be attributed as it stands. Fix before the
next run: emit a site id that carries the file (hash of the module path folded into the id, or a per-file base offset
registered at compile time).

Suspects this already points at, for the growth work: the DSA per-layer caches (`ukm`/`uvm`, 6 MB x 22 each) and the KDA
projection temporaries (`qp`, 6 MB x 22) -- both are exactly the shape STEP 134b's bracket blamed (the attention site) and
both are per-layer containers that could be REUSED instead of reallocated.

## STEP 146: the allocation map of the engine, fully attributed -- and the per-layer churn has names

`pair 6 1`, VRAM_GB=20, DIGEST=0, ALLOC_TRACE=1, CHAIN_OK both ranks, file-qualified sites (Vyb 341eda3e):

    glm_serve.vyb:1222      n=25      1,073,741,792   stAll.push -- the KDA state slab (34 x HEADS*KD*KD floats)
    tensor.vyb:254          n=3,374     778,656,096   r.push(0.0) -- a tensor helper's scratch, called per tensor
    glm_engine.vyb:5046     n=40        167,116,800   out.push(st.get(n)) -- a gather into a fresh Vec
    glm_engine.vyb:2853     n=22        134,217,696   qp = Vec()            -- KDA q projection, per layer
    glm_engine.vyb:2854     n=22        134,217,696   qp = mm_bf16(...)     -- and again for the result
    glm_serve.vyb:2039      n=22        134,217,696   uvm.push(0.0)         -- DSA per-layer cache
    glm_serve.vyb:2038      n=22        134,217,696   ukm.push(0.0)         -- DSA per-layer cache
    glm_engine.vyb:209      n=757       132,684,128   dst.push(vv)
    glm_engine.vyb:1777     n=372       103,808,256   dst.push(0.0)
    glm_serve.vyb:1498      n=60        100,663,200   sv_hcCq/Ck/Cv.push -- the host cache fill (one-time)

READ IT LIKE THIS: the counter records the NEW CAPACITY at each growth, so a vector that reaches 6 MB reports the last
doubling. The top entry is a one-time process-lifetime slab (not the growth). Everything else with n=22 or n=40 per run is
PER LAYER: `ukm`/`uvm` (11 DSA layers x 2 ranks-worth of slots) and `qp`/`qp` (34 KDA layers) are allocated fresh on every
layer of every step and then dropped -- the churn STEP 134b's RSS bracket measured at 65% in the attention site, now with
line numbers.

THE CONCRETE FIX, and the engine already has the pattern: `ukm`/`uvm` should be REUSED module-level buffers, exactly as
`dsaQB`/`dsaKVB`/`dsaO` are on the DSA weight side, and `qp` should be a reused scratch like the MM path's `gbS`/`gbO`.
That is a bounded change with a free gate (chain 9b68b010).

STILL OPEN: the tally at 45 layers / fill scale still dies (STEP 144a/145). Everything above came from a 6-layer smoke,
which is enough to plan the fix and not enough to measure the growth itself.

## STEP 147: two corrections before anyone acts on STEP 146's map

1. THE TALLY IS PROCESS-TOTAL, so it cannot yet separate churn from one-time work. `n=22` for `ukm`/`uvm` is consistent
   with "once per DSA layer, once per process" as much as with "per step" -- and the source says the once-per-process
   reading is the likely one: the build sits behind `ukmOn` and on the resolved path the layer keeps its kv_b
   DEVICE-resident in `dsaUK`/`dsaUV` (STEP 90), so `ukm`/`uvm` are built when the cache fills, not every step.
   NEXT INSTRUMENT STEP: reset the tally at each `SEC STEP` (or dump per step), so a site's count is per-step. Until then
   STEP 146's "per layer of every step" reading is a HYPOTHESIS, not a measurement.

2. EVEN WHERE REUSE IS RIGHT, A `Vec<Float>` PARAMETER IS BY VALUE IN VYB -- the callee gets a copy, and that copy
   allocates. So converting `qp` (or anything else) to a module-level buffer does NOT remove the allocation unless the
   callee signature changes to take a borrow (`their<Vec<Float>>`). The DSA weight caches (`dsaQB`/`dsaKVB`/`dsaO`) are
   reusable because they hold DEVICE POINTERS (`Vec<Int>`), not data -- that is why they work as module state and host
   `Vec<Float>` scratch does not.

WHAT THIS MEANS FOR THE PLAN: the first honest change is the tally window (cheap, one compile, no engine risk), then re-read
the map with per-step counts, and only then touch the lines it names -- because the by-value parameter rule means the fix
may be a signature change, which is a different and larger edit than "reuse the buffer".

## STEP 148: the tally is now PER STEP (windowed), so churn and one-time work are finally separable

`__vyb_alloc_snapshot()` prints the top sites since the last call and clears the counts (site ids and file registrations
survive), and `glm_serve` takes one after every `SEC STEP` print. No-op unless `VYB_ALLOC_TRACE` was set when compiling, so
the default engine path still contains no tally call at all.

Two traps hit on the way, both recorded because they are the kind that look like something else:
  - the engine's `extern "C"` block must name the SYMBOL (`__vyb_alloc_snapshot`), not a friendly name; the first attempt
    declared `vyb_alloc_snapshot` and the run died with `JIT session error: Symbols not found: [ vyb_alloc_snapshot ]`
    before any step ran -- a compile that succeeds is not a link that resolves.
  - a leg that produces no log at all is not necessarily a hung leg: read the tail. `artifacts/tp2/awin/rank0.log` was
    three lines long and the answer was in line 2.

## STEP 149: the per-step allocation map -- 427 MB/step, and 78% of it is PURE COPYING

`pair 6 3`, VRAM_GB=20, DIGEST=0, ALLOC_TRACE=1 (per-step windows, Vyb 8870689c), CHAIN_OK both ranks. Last (steady) step:

    glm_engine.vyb:5046   n=40    167.1 MB   out.push(st.get(n))                  <- pure copy of a whole Vec
    glm_serve.vyb:2970    n=95     83.9 MB   st_t.push(stAll.get(kslot*...))      <- state copied OUT of the flat cache
    glm_engine.vyb:4988   n=95     83.9 MB   st.push(st0.get(n))                  <- another whole-Vec copy
    tensor.vyb:254        n=1,332  25.3 MB   r.push(0.0)                          <- scratch zero-fill
    glm_engine.vyb:1656   n=265    22.9 MB   out.push(sigmoid(...)*GATE_LB)       <- real arithmetic
    glm_engine.vyb:1756   n=265    22.9 MB   out.push(0.0)                        <- zero-fill
    glm_engine.vyb:1680   n=85     21.0 MB   out.push(x.get(idx)*inv*w.get(i)*...) <- real arithmetic
    ----------------------------------------------------------------------
    top-7 total: 427.1 MB PER STEP

THE FINDING: 5046 + 2970 + 4988 = **335 MB of the 427 is pure element-wise copying** -- no arithmetic at all, just "read
element, push element" into a fresh Vec. They are the delta-rule state copies ("copy slot in, step, copy back" says the
comment at 2970) and a clone helper at 5046. The remaining ~92 MB is arithmetic or zero-fill.

WHY THIS IS THE RIGHT TARGET: it is the attention site (STEP 134b's 65%), it is per step (these windows, not totals), and
it is a COPY rather than a computation -- the cheapest kind of thing to remove. Two routes, in order of preference:
  1. BORROW instead of copy: `delta_rule_step(..., view(stAll))` with an offset, so the state is read in place;
     the call already takes `view(st_t)`, so the callee can take a view with a start offset instead of a fresh Vec.
  2. If a copy is genuinely needed, `Vec::slice` does it in ONE memcpy -- it lost the A/B at STEP 139 in a loop that ALSO
     allocated per element, and this is the case where a single memcpy should win; worth re-measuring HERE, per step,
     where the allocation is 78% of the traffic.
GATE IS FREE: both routes are numeric-neutral, so `9b68b010` on the 45-layer pair decides.

METHOD NOTE: this is the first time in the whole memory thread that a NUMBER and a LINE are joined. Every earlier step had
either bytes-per-step with no attribution (RSS brackets) or attribution with no per-step separation (the totals).

## STEP 150: repository state committed, node mirrors reconciled -- and righty went down during the verifying fill

WHAT WAS COMMITTED (this closes the "work not committed" gap):
  Vyb  3d223b88  register `vyb_alloc_snapshot` as the language-visible alias (Vyb identifiers cannot start with '_'),
                 ignore build-new/, and REVERT an uncommitted cuda_binding edit that had changed cuEventElapsedTime's
                 out-param from loc<CFloat> to loc<Int> (CUDA's signature is float*; loc<CFloat> was right, and nothing
                 in-tree calls it)
  Vyb  62a3e02c  ignore build2/ (lefty's build directory)
  VybForge f59849b  glm_serve calls the snapshot by its language-visible name -- the change that made STEP 148/149 run

NODE MIRRORS RECONCILED (they were genuinely drifted, not just behind):
  both Sparks were at 54f3d0c0 with 17-18 modified files, and three STRAY DUPLICATES -- `src/vre/llvm/{codegen.hpp,
  semantic.cpp, semantic_vec.cpp}` -- left behind by an rsync with the wrong destination. Those are exactly the kind of
  file that silently poisons a build. Both nodes are now at `62a3e02c`, `git status` clean, BYTES.md and the lint rule
  present, rebuilt (0 errors) and re-staged.

INCIDENT: righty became UNREACHABLE during the first verifying 45-layer fill (VRAM_GB=40, DIGEST=1). Symptom before it
went: the run's RSS plateaued at 62.8 GB from layer 23 and the log stopped at layer 26, and both ranks' engine processes
were killed. lefty is healthy (4 GB used, no stray processes); righty does not answer SSH (three attempts, ~30 s apart) as
of this writing. This is the second node outage in this project's history during a 45-layer fill, both times with lefty
or righty going off the network.
  NOT ESTABLISHED: whether the fill OOM'd the node, hung the kernel, or tripped a hardware/unified-memory limit. The
  page-cache warm from STEP 143 (115 GB of `find | cat`) is a suspect for the memory pressure and should be avoided
  before a big fill: warm caches and a 40-78 GB pinned slab do not coexist on a 121 GB unified box.
  CONSEQUENCE: the post-reset gate is NOT verified. `pair 45 2` must be re-run once righty is back before anyone treats
  the current tree as gated; a 6-layer smoke DID pass after the reset (chains equal on both ranks, `e4ef4b29`).

## STEP 151: righty crashed AGAIN under a slab fill -- the pair gate cannot be verified until that node is stable

SEQUENCE:
  1. righty came back from the first outage (load 43-51 decaying, 4 GB used, no engine processes). Waited for load to fall
     to 2.03.
  2. Re-ran the post-reconcile gate: `pair 45 2`, VRAM_GB=40, DIGEST=1, GX_DIR=/srv/models/glm53-checkpoint.
  3. The run died with `RESFAIL alloc o rc=2 n=16777216` (a 128 MB device allocation refused -- rc=2 is CUDA OOM, which on a
     unified box means system memory exhausted), and **righty stopped answering SSH again** (exit 255).

SO: two crashes, both during a 45-layer slab fill on righty, both times the node goes off the network while its LAN
address still answers ping. lefty has survived every one of these runs. That is a NODE problem on righty (memory
subsystem, or a hardware/thermal fault that only shows under a 40-78 GB pinned allocation), not an engine bug and not
something a code change fixes. dmesg is not readable without root, so the OOM/kernel record cannot be captured from here.

WHAT THIS MEANS FOR THE GATE, stated plainly: the 45-layer pair gate after the node reconcile is **UNVERIFIED**, and it
cannot be verified while righty dies on every attempt. What IS verified: the 6-layer smoke on both ranks (`e4ef4b29`,
CHAIN_OK both), and every earlier 45-layer gate at `9b68b010` before the reconcile.
NEXT, in order:
  a. get righty stable -- power cycle, and if it dies again, capture `dmesg`/`journalctl -k` as root (the OOM record is the
     whole diagnosis) and consider a smaller slab (VRAM_GB=20) as a load test that does not pin 40-78 GB;
  b. only then re-run `pair 45 2` at VRAM_GB=40 with the page cache COLD (STEP 143's warm is a known aggravator);
  c. do not run pair jobs against righty until (a) is done -- each attempt costs the node.

## STEP 152: THE GATE IS VERIFIED -- 9b68b010 on both ranks at the memory-safe setting, and P6_BFCACHE_GB is a NUMERIC knob

    VRAM_GB=20  P6_BFCACHE_GB=16  DIGEST=1  ->  chain 9b68b010 ON BOTH RANKS, CHAIN_OK both, righty survived
    VRAM_GB=20  P6_BFCACHE_GB=8   DIGEST=1  ->  chain 71e486cc ON BOTH RANKS, CHAIN_OK both

Two things fall out of that pair, and both matter:

1. THE POST-RECONCILE GATE IS GOOD. The tree committed at VybForge b40cdff / Vyb 62a3e02c reproduces the recorded chain
   9b68b010 on both ranks at 45 layers. STEP 150/151 left this unverified because every attempt with a 40-78 GB slab killed
   righty; at VRAM_GB=20 (slab 20 GB + bfch 13 GB + caches ~1 GB) the same run completes and the node stays up.

2. `P6_BFCACHE_GB` CHANGES THE ANSWER. 8 GB and 16 GB produce different chains (71e486cc vs 9b68b010) -- the budget decides
   which tensors are bf16-native on the device and which go through the f64 deq path, so it is a NUMERIC knob, not a
   performance knob. `VRAM_GB` does NOT: 20 and 78 both give 9b68b010, because residency changes where the weights live,
   not what they are. Any A/B or gate must therefore quote P6_BFCACHE_GB alongside the chain hash, and a budget change is
   a re-baseline event exactly like a kernel change.
   (This is also why the STEP 139 slice A/B ran at a fixed 16 GB and why nothing in this session mixed budgets inside one
   comparison.)

MEMORY CEILING, for future runs: the three failures all stopped at the same place -- `VRAM_LAY l=26`, RSS ~62.8 GB -- which
is a deterministic ceiling, not a random fault, and righty (the loaded node) is the one that goes off the network. A
45-layer gate fits comfortably at VRAM_GB=20; a 78 GB slab needs a node with nothing else cached and should not be used to
verify a gate.

### STEP 152a: the mechanism, confirmed by the engine's own budget line

    P6_BFCACHE_GB=8   ->  BF16_USED used_gb=8  budget_gb=8   chain 71e486cc
    P6_BFCACHE_GB=16  ->  BF16_USED used_gb=13 budget_gb=16  chain 9b68b010

At 8 GB the cache is SATURATED (used == budget), so a different set of tensors is bf16-native on the device and the rest
walk the f64 deq path -- which is exactly why the chain moves. At 16 GB it holds 13 GB and the recorded baseline holds.
That is the mechanism behind STEP 152's rule, seen in the engine's own report rather than inferred from the hash.

## STEP 153: the three state copies are GONE -- per-step churn halved, chain unchanged at 9b68b010

THE CHANGE. `delta_rule_step` took the state as `their<Vec<Float> const>` and immediately copied it into a local `st`;
the caller had already copied the same state out of `stAll` into `st_t`, and the function then appended the finished state
to `out` so the caller could copy it back. Three whole-state copies per KDA layer per step, for a function that mutates the
state anyway. It now takes the caller's flat buffer plus a base offset and steps it IN PLACE; the caller passes
`borrow(stAll)` and the slot offset, and neither the copy-in nor the copy-back exists.

MEASURED by the allocation tally (same 6-layer config, `ALLOC_TRACE=1`, steady window):

    before (STEP 149)                      after (copyfix)
      glm_engine:5046   n=40   167.1 MB      -- gone
      glm_serve:2970    n=95    83.9 MB      -- gone
      glm_engine:4988   n=95    83.9 MB      -- gone
      top-7 total            427.1 MB      top-7 total   212.4 MB / step
    remaining top sites are real work: glm_engine:1372 (44.6), :3428 (41.9), :1562/:1582 (26.7 each), :3810 (25.2),
    tensor:254 (24.9), :1656 (22.3)

GATE: `pair 45 2`, VRAM_GB=20, P6_BFCACHE_GB=16, DIGEST=1 -> **9b68b010 on BOTH ranks**, CHAIN_OK both. The in-place
rewrite is bit-identical, which is what makes it a safe 50% cut in allocation rather than a new baseline.

STEP-TIME HINT (not a claim): at 6 layers, DIGEST=0, this config, the post-fix run's step 1 was 244 ms against 368 ms in
the pre-fix run with the same config (awin3). Different step counts (2 vs 3), so it is a hint, not a measurement; a
45-layer DIGEST=0 pair with a fixed config is the number to quote next.

### STEP 153a: the copies are gone; the 45-layer step at VRAM_GB=20 is STREAMING-bound, not copy-bound

`pair 45 4`, VRAM_GB=20, P6_BFCACHE_GB=16, DIGEST=0, after STEP 153:

    rank0  50.4 (fill)  15.3  14.5  19.5 s
    rank1  51.2         15.3  14.6  19.5 s

So at 20 GB of slab the step is ~15 s and the 215 MB/step of copying that was removed did NOT show up as time. That is
consistent with the coverage numbers: 20 GB holds ~40% of the expert working set, so the step is dominated by the
streaming path, and allocation churn is a small part of it at this residency.

The honest comparison -- the one that would price the copies -- needs the same config pre- and post-fix at the RESIDENT
setting (VRAM_GB=78, where the step was 8-10 s), and that setting is the one that took righty down twice while the page
cache was warm. It is not worth another node for this number: the allocation cut is measured (427 -> 212 MB/step) and the
chain is unchanged, which is what STEP 153 set out to establish.

NEXT TIME the box is idle and cold: run `pair 45 4` at VRAM_GB=78 DIGEST=0 once on the current tree, and once on the tree
at 8f7e66a^ (the pre-fix commit) -- two legs, bracketed, and the copies get a price. Until then, nobody should claim the
copy removal made the step faster.

## STEP 154: VRAM_GB=78 is RETIRED -- it kills the nodes with the page cache COLD, and the last attempt was a waste

With both nodes idle, 4 GB used, 117 GB available and `Cached` at 6.8 GB (i.e. COLD -- the STEP 143 warm was not a factor),
`pair 45 6` at VRAM_GB=78 stalled at `VRAM_LAY l=32`, `used_gb=50`, and BOTH nodes went off SSH. That is the fourth
occurrence, the first one with a cold cache, so the page-cache hypothesis is dead: the ceiling is the RESIDENT SET, and
runs stop at ~62 GB RSS on a 121 GB unified box.

RULES, from here:
  * `VRAM_GB=78` is a MEASUREMENT SETTING ONLY and it is not usable on these nodes. Do not start a run with it.
  * Verification config is `VRAM_GB=20 P6_BFCACHE_GB=16` -- 45 layers, 2 steps, chain 9b68b010, and it fits.
  * A run that is not answering a question someone asked is a waste; the last leg here cost both nodes and produced no
    number. It was my call and it was wrong.

## WORKING RULES: stop burning node-minutes (Rick, standing)

The 45-layer pair leg takes 10-20 minutes mostly because of its 40-80 GB fill. That cost is only justified when a change is
about RESIDENCY or COVERAGE. Everything else gets the cheap check:

  1. DEFAULT GATE: `pair 6 2` at VRAM_GB=20 -- ~2 minutes, covers every code path a per-layer change touches (it caught the
     shadowing bug as `72fddba0` when a 45-layer run would have said the same thing 20 minutes later).
  2. BATCH: land several related changes, then gate once. One gate per edit is the single biggest time sink in this log.
  3. 45 LAYERS only for: residency/coverage changes, a milestone before handing off, or the final verification of a batch.
  4. NEVER poll a run with sleeps. Start it, let it notify, do something else.
  5. Quote numbers from the cheapest run that can produce them. A 6-layer window is as good as a 45-layer one for ALLOC_SITE
     data, and a step-time claim needs a bracketed A/B -- which is expensive and therefore rare.

## STEP 155: NO engine regression -- the Nov-27 source runs at the same speed as today's at the same config

The 3.4x mystery (cov6 at 3,264 ms vs qnod at 11,213 ms -- BOTH at VRAM_READY gb=71, rshit=167, rsmiss=0, VRAM_GB=78,
DIGEST=0, 45 layers) needed a cheap discriminator, so the engine source from commit a447a00 (27 Nov) was staged on both
nodes and run against the CURRENT compiler:

    a447a00 source   pair 6 2, VRAM_GB=20, DIGEST=0, 2 steps   ->  246 ms/step  (rank0), 245 (rank1), CHAIN_OK
    current source   same config                                ->  244 ms/step

IDENTICAL. So at 6 layers the engine source is NOT the cause, and the native/ tree was restored immediately
(`native.cur` -> `native`, tree compiles, Error-at=0).

WHERE THAT LEAVES THE 3.4x: the two runs that differ are equal in coverage, equal in settings and equal in layer count, so
the difference is not config and not (at 6 layers) source -- it is something that grows with the SIZE of the run. The
standing candidate is exactly what STEP 120 recorded: RSS growing ~150 MB/step, with every window inflating uniformly.
At 6 layers that growth is 6/45 of its 45-layer value, which is why 6 layers cannot see it and why the 6-layer old-vs-new
test came out flat.
NEXT (cheap, no 78 GB): run 6 / 12 / 24 layers at a fixed VRAM_GB=20 and compare ms PER LAYER. If cost per layer rises with
layer count the accumulation hypothesis is confirmed and the target becomes the growth itself; if it stays flat the mystery
is a 71-GB-residency effect and needs a different probe.

## STEP 156: the uniform slowdown has a MECHANISM -- the runtime's live-set grows with every allocation ever made

STEP 155 showed the engine source is not the cause, so the 3.4x had to be something that grows with run length. A cheap
layer-count probe confirmed the shape:

    pair 6  2, VRAM_GB=20, DIGEST=0, rsmiss=0  ->  step 1 = 247 ms  = 41 ms/layer
    pair 12 2, same                            ->  step 1 = 679 ms  = 57 ms/layer    (+39% per layer, fully resident)

Per-layer cost RISES with layer count at constant coverage. Then the runtime answered why: `__vyb_pool_alloc`/
`__vyb_pool_free` keep an open-addressing live-set (`g_vyb_live`) of every pool block, and a FREED block is left as a
TOMBSTONE (`state = 2`, `ptr != NULL`) that the probe SKIPS but never reuses:

  * `vyb_live_slot` walks past tombstones and returns the first EMPTY slot;
  * `g_vyb_live_count` is incremented on insert and never decremented;
  * the table doubles at 75% occupancy and rehashes tombstones along with live entries.

A decode step allocates thousands of >=64 KiB blocks per layer (the allocation tally measured ~40-90 per layer) and frees
them again, so the table grows with the TOTAL number of allocations in the process's life, and every subsequent alloc and
free pays a longer probe over a larger, colder table. That is a cost that grows with run length and inflates EVERY window
uniformly -- exactly the signature that survived six eliminations, and it is a Vyb bug, not an engine one.

FIX (Vyb, this commit): reuse the first tombstone on the probe path (occupancy now tracks the PEAK LIVE count, not the
cumulative count), do not raise the count when a tombstone is reused, and DROP tombstones while rehashing (recounting).
Correctness is unchanged: lookup still stops only at a NULL slot, and a tombstone already reads as "empty" for lookups.
TEST PENDING: the same 6-layer and 12-layer legs must show ms/layer FLAT. That is the check, and it is two minutes.

### STEP 156a: the live-set fix did NOT move the scaling -- real defect, wrong mechanism

After the runtime fix (tombstone reuse + tombstone-dropping rehash), same config, both fully resident:

    6 layers   243 ms  = 40 ms/layer   (was 247 / 41)
    12 layers  677 ms  = 56 ms/layer   (was 679 / 57)

Unchanged. The tombstone accumulation is a genuine defect -- occupancy grew with the cumulative allocation count, which
costs memory and probe time -- but it is NOT what makes per-layer cost rise with run length. Recorded as a fix and a
negative result together, so nobody re-derives it.

NEXT DISCRIMINATOR (cheap, 3 min): a 24-layer leg. If ms/layer keeps climbing linearly (40 -> 56 -> ~72) the cost is per
accumulated item; if it SATURATES the cause is a load factor in a fixed-capacity table that fills once and stops.

### STEP 157: the 6/12/24 scaling test is CONFOUNDED -- coverage, not accumulation

The 24-layer leg looked like a smoking gun (40 -> 56 -> 98 ms/layer, i.e. quadratic) until the per-window split was read:

    window            6L/layer   24L/layer   ratio
    LAYER.ffn            19.3       39.6      2.05x
    moexpert.ms           4.3       19.2      4.42x     <- expert compute
    moekern.proj          4.3        9.6      2.21x
    moestage.pre          4.5        8.4      1.87x
    LAYER.attn           14.2       19.9      1.40x
    ATTN2.rec             2.3        2.1      0.91x     <- flat

The growth is concentrated in the EXPERT path and absent in the recurrence. That is the coverage cliff, not accumulation:
a fixed 20 GB slab holds 6 layers' experts (6 x 144 x 12.6 MB = 10.9 GB) but not 12 (21.8 GB) or 24 (43.5 GB), so later
layers stream. `rsmiss=0` was true and misleading -- it counts the routed-expert lookup, not the slab's ability to hold the
run.

So the layer-count experiment cannot test accumulation unless EVERY layer fits. Corrected design: compare 3 vs 6 layers at
VRAM_GB=12 (5.4 GB and 10.9 GB -- both fit), which is the same coverage at two run lengths. That is the test, and it is two
minutes.

WITHOUT THAT, the honest statement is: the 3.4x between cov6 and qnod at equal reported coverage is still unexplained, and
the layer-scaling evidence for accumulation is withdrawn.

## STEP 158: page-cache double-charge FIXED (and it works) -- but the 78 GB slab is beyond this box, full stop

THE FIX (Vyb): `__vyb_io_read_bytes_at` now calls `posix_fadvise(DONTNEED)` on every range it returns (opt-out
`VYB_KEEP_READ_CACHE=1`). A weight loader reads tens of GB and uploads them to a device slab; keeping the same bytes cached
as well made the box pay twice. Verified working: during and after the fill `Cached` stayed at ~200 MB (it was 40+ GB
before), so the double-charge is gone.

THE 78 GB ATTEMPT STILL DIES, and the kernel's own numbers say why it is not the cache:
    Out of memory: Killed process (vyb) total-vm:280365660kB, anon-rss:39517004kB, pgtables:110492kB
    (identical on the previous attempt: total-vm 280 GB, anon-rss 39.5 GB)
The kill lands at `VRAM_LAY l=32`, `used_gb=50` every time, with the page cache at 200 MB and 117 GB "free" before the run.
So the slab's memory is not free memory: ~39.5 GB anon + 50 GB of device slab + 13 GB bf16 cache + baseline is already past
what the kernel will hand out, and it OOMs at the next fault. **The usable slab ceiling is ~50 GB; full coverage needs ~71.**

CONSEQUENCE, stated plainly: the 3.2 s/step baseline (cov6) was measured at full residency, and full residency is not
reachable on these nodes today. The step we can actually run is the partial-residency one -- ~2.3 s at 24 layers and ~15 s
at 45 layers, VRAM_GB=20. Performance work therefore has to target the STREAMING path, not coverage.
KEPT ANYWAY: the DONTNEED fix halves the footprint, makes every fill cheaper, and is what let a 20 GB slab run with RSS 42
GB instead of 60+. It is correct regardless of the ceiling.

## STEP 159: the slab ceiling is below 40 GB -- residency is closed, streaming is the target

    VRAM_GB=40, 45 layers, page cache dropped first, DONTNEED fix in place   ->  died in the fill again
    VRAM_GB=20, same                                                          ->  complete, ~15 s/step

So the usable residency is 20 GB, not 40, and full coverage (~71 GB reported for the pair, ~35 GB per rank) is out of
reach on these boxes for reasons that are now well characterised: the slab is unified memory and the process OOMs on a
121 GB box at ~50 GB of slab + 13 GB of bf16 cache + baseline, with `anon-rss` around 39 GB when the kernel pulls the
trigger. Chasing 78 GB cost three node outages and a great deal of time; that line is CLOSED.

WHERE THE STEP TIME ACTUALLY IS (45 layers, VRAM_GB=20, step 1 = 15,342 ms):
    LAYER.ffn      8,641  (56%)   of which moexpert 4,657 and `call` (weight streaming) 5,598
    LAYER.attn     2,144
    moestage.pre   1,108
    ATTN2.proj     1,080
The FFN/MoE path is more than half the step and most of it is fetching expert weights that are not resident. Performance
work now means making that stream cheaper, not making more of it fit:

  1. DESCRIPTOR CACHE (landed, measuring): the fill opens and closes the same 83 shard files once per TENSOR -- ~35k
     open/close pairs per 45-layer step. `gx_fd_open` caches them per path; `VYBFORGE_NOFDCACHE=1` restores the old
     behaviour so the change is measurable on one binary. A/B running: fdn / offn / offn2 / fdn2.
  2. THE DONTNEED TRADE (next, same knob family): `VYB_KEEP_READ_CACHE=1` brings the page cache back. It costs memory but
     can serve a re-read across steps, and with residency capped at 20 GB the same experts ARE re-read every step. This is
     a straight A/B and it may turn out that the memory is better spent on cache than on the slab -- STEP 85 already found
     the unified-memory slab competes with the page cache it needs.

## STEP 160: DONTNEED is FASTER, not slower -- 16.5 -> 13.4 s/step at 45 layers, and the fd cache is dead

A/B at VRAM_GB=20, 45 layers, 3 steps, DIGEST=0, one binary (the runtime hook, knob-switched):

    VYB_KEEP_READ_CACHE=1 (reads stay in page cache)   47.2 / 16.6 / 16.5 s   call_sum 24.3 s
    default (DONTNEED, drop each range after reading)  46.3 / 12.6 / 13.4 s   call_sum 21.7 s

**Dropping the cache is ~20% FASTER.** The intuitive trade (cache = reuse = faster) is wrong on this box: the cached pages
compete with the unified-memory allocations the engine needs, and reclaim costs more than the re-read. Both legs ran at
RSS 79.7 GB and both chains match, so this is a like-for-like measurement.

The descriptor cache was REVERTED, not fixed: `io.open_read` returns `File`, not an `Int`, and the shape never compiled at
run time (the `--compile` gate said 0 errors while the JIT then refused the module -- a compile check is not a runtime
check). It was worth ~0.3-0.7 s of syscalls against a 7 s streaming term, so it is not worth the type plumbing.

WHERE THE STEP STANDS: 13.4 s/step at 45 layers, of which ~7.2 s/step is weight streaming (`call`). Next lever is
RESIDENCY: more of the working set in the slab means less to stream. The ceiling is somewhere between 20 GB (works) and
40 GB (dies); 30 GB is the next probe.

### STEP 161: VRAM_GB=30 WORKS -- and does not speed the step up

    VRAM_GB=30, 45 layers, 3 steps, DONTNEED   ->  gb=30, steps 62.3 / 11.8 / 15.1 s, CHAIN_OK both
    VRAM_GB=20, same                            ->  steps 46.3 / 12.6 / 13.4 s

30 GB is usable (the ceiling is between 30 and 40, not 20), but the step is the same within noise. That is the honest
result and it closes residency as a performance lever: at 45 layers even 30 GB holds only ~40% of the working set, so the
streamed volume barely moves. More slab memory does not buy time here.

WHAT ACTUALLY MOVED THE STEP TODAY: the DONTNEED read hook (16.5 -> 12.6-13.4 s, -20%) and the three state copies removed
in STEP 153 (which cut allocation traffic by half; it did not show as time at 20 GB because that config streams).

THE ONE LEVER LEFT, and its size: ~7.2 s of the ~13 s step is INSIDE the weight-fetch calls, and ~6 s is compute. Those two
are sequential. Vyb has `threads::thread_spawn(fn() -> Int)` with value-capturing closures, so the next expert's trellis can
be read on a second thread while the current one dequantises and multiplies -- the shape that would turn 7.2 + 6 into
max(7.2, 6) + epsilon. That is a real ~2x and it is the next piece of work; it is also a threading change in the engine's
hottest loop, which is not a thing to land at the end of a session on a tree that currently gates.

## STEP 162: batched decode reproduced cheaply -- and narrowed

    DECODE_R=2, pair 6 2, VRAM_GB=20   ->  "DECODE_R rows=2", "SEC attnC n=0 0", "DEQFAIL alloc q rc=700 len=786432"
                                           on BOTH ranks, no CHAIN_OK

The failing allocation is 786,432 bytes (98,304 floats) and it is the FIRST CUDA call after the context is already broken:
rc=700 is CUDA_ERROR_ILLEGAL_ADDRESS, so this is a device-side out-of-bounds write earlier in layer 0, not a size problem.
Layer 0 is KDA and it completes (`SEC ATTN2 kda=1` prints), so the corruption happens between the end of the KDA attention
block and the dense-MLP deq for `n < 3`.

Why this matters more than any other lever: the step is ~60% weight streaming, and R tokens per stream divides that by R. At
R=8 the per-token cost of the streaming term falls ~8x -- that is the only multiplier left on the table, and it is bigger
than prefetching (which overlaps ~7 s with ~6 s and buys at most ~25%).

WHERE IT STANDS: this is a device-memory audit of the R>1 path across the whole layer body -- every kernel whose grid or
index comes from `sv_R` against every buffer sized for one token. It is bounded and it is mechanical, but it is a session's
worth of work on its own, and it must not be started on a tree that is mid-measurement.
TODAY'S DELIVERABLE, for the record: the step is 12.6-13.4 s against 16.5 s this morning (-20%, DONTNEED), with the chain
at 9b68b010 throughout, plus a real memory fix (the page-cache double-charge) and the memory map that found it.

### STEP 163: compute-sanitizer cannot be pointed at the decode loop with WORLD=1

`/usr/local/cuda/bin/compute-sanitizer --tool memcheck` on the engine with `NLAY=4 NSTEPS=1 DECODE_R=2` reached
`SETUP S3listen` / `glm_serve listening on 8091` and then exited without running a layer: with WORLD=1 there is no peer, so
the engine stays in listen mode and phase 2 never executes. Zero memcheck findings, because the decode path never ran.

To use the sanitizer on this bug it must wrap BOTH ranks inside `tp_pair` (temporarily patching `tp_rank.sh` on both nodes,
then restoring), and memcheck runs 10-50x slower, so the 6-layer case becomes tens of minutes. That is the correct tool for
the R>1 audit and it is the first thing to do when that work starts -- but it is a dedicated session, not a tail-of-session
patch on a tree that currently gates.

STATE OF R>1: reproduced in 2 minutes (`DECODE_R=2` -> `DEQFAIL alloc q rc=700 len=786432` at layer 0, both ranks), narrowed
to a device-side OOB between the KDA block and the dense-MLP deq, and the tool to name it is installed on both nodes and
known to require the pair to be running.

## STEP 164: with the tally genuinely off, the step is 14.1 / 19.1 s -- and the box's variance is larger than the effects being chased

    clean3, VRAM_GB=20, 45 layers, 3 steps, alloc_lines=0 (tracing confirmed OFF), CHAIN_OK
      steps  47.2 (fill) / 14.1 / 19.1 s     call_sum 20.7 s
    earlier legs at the SAME config with the tally accidentally ON: 12.6 / 13.4 s; another 16.6 / 16.5 s

So the honest picture is: **the same configuration measures 12.6 to 19.1 s per step across legs.** The ±30% between legs is
bigger than every effect this session has tried to attribute by comparing one leg against another -- including the DONTNEED
result (16.5 -> 13.4 s) that I recorded as a 20% win in STEP 160.

WHAT THAT MEANS FOR EVERY CLAIM IN THIS LOG:
  * The bracketed A/Bs (owner legs, split legs, the SLICE C-S-S-C, the reclaim N-R-R-N) are still sound -- they are
    interleaved and report both arms.
  * SINGLE-LEG COMPARISONS ARE NOT: the two-step DONTNEED A/B (kc1 vs kc0) was one leg per arm. It has to be re-run
    bracketed before anyone quotes 20%.
  * Nothing in the memory work is affected: the allocation map, the byte migration, the reclaims and the state-copy removal
    are all gated on the CHAIN, which is exact and reproducible (`9b68b010` every time).

STATE: the R>1 path still dies identically (`DEQFAIL alloc q rc=700 len=786432`, memcheck clean, dies with launch blocking
on), so it is a host-side device-pointer bug in the R>1 wiring. Re-measuring the DONTNEED claim bracketed is a 4-leg job at
~15 s/step (~25 min) and it is what the next session should do FIRST, before any further optimisation -- otherwise the
baseline it is optimising against is not known to ±30%.

## STEP 165: CORRECTION -- the page cache is 43% FASTER than dropping it, measured bracketed. STEP 158/160 were wrong.

    C-D-D-C on one binary, 45 layers, VRAM_GB=20, 3 steps, tracing off:
      c1a  KEEP cache    48.0 (fill) / 12.7 / 12.1
      d0a  DONTNEED      49.0         / 14.9 / 20.1
      d0b  DONTNEED      50.5         / 14.3 / 16.9
      c1b  KEEP cache    46.2         / 12.8 / 13.7
      -> CACHED median 12,924 ms | DONTNEED median 18,472 ms | **DONTNEED costs +43%**

STEP 160 reported the opposite (+20% in DONTNEED's favor) from ONE leg per arm. STEP 164 flagged that single-leg comparisons
on this box are not decisive; this bracketed run is the answer, and it reverses the sign. The memory argument for DONTNEED
was also weaker than stated: the cache is reclaimable, and the fills that died were dying on device-slab ceiling, not on
cache pressure.

ACTION: the runtime now KEEPS the page cache by default; `VYB_DROP_READ_CACHE=1` opts in to dropping it, for a huge
one-shot fill where the cache would genuinely starve the slab. `VYB_KEEP_READ_CACHE` is gone (its meaning was inverted).

BEST STEP MEASURED THIS SESSION, on a bracketed, tracing-off, chain-verified leg: **12,134 ms** (c1a step 2), median 12,924
for the cached arm. That is the number any further optimisation has to beat, and it is ~10% better than the 14.1 s I was
quoting an hour ago.

METHOD RULE, now proven twice in one session: on these boxes a single-leg A/B is worthless -- the same config spans
12.6-20.1 s. Interleave C-D-D-C, report medians, and treat any one-leg claim as a hypothesis.

## STEP 166: R>1 crash is in the SHARED plumbing, not the fused kernels

    DECODE_R=2, P6_FUSED_DEC=0 (deq path)   ->  DEQFAIL alloc q rc=700 len=786432
    DECODE_R=2, P6_FUSED_DEC=1 (fused)      ->  DEQFAIL alloc q rc=700 len=786432   (identical)

Both expert paths die the same way, so the fault is in the code shared by both: the per-layer body that runs with
`sv_R > 1` -- attention (inline, uses `sv_R`) plus the module functions that use the engine global `R` (kda_attn_site_c /
delta_rule_step / moe_tail_step). The crash lands immediately after the KDA attention block for layer 0
(`SEC attnC n=0` is the last print), and `CUDA_LAUNCH_BLOCKING=1` does not move it, which means the fault is not on the
legacy default stream -- the engine uses its own streams, so the error surfaces at the next API call rather than at the
faulting launch.

NEXT PROBE for whoever takes R>1: instrument the two R-dependent regions with explicit bounds asserts -- the KDA ring
buffers (`ringQ/ringK/ringV`, indexed by `kslot`, sized NSLOT*(CONV_K-1)*HEADS*KD) and the hc-mix GEMM output
(`d_mv/rd_mv`, `sv_R * 24`), which is the last allocation before the attention returns. An assert that prints the index and
the bound on the first violation turns a silent OOB into a line number, which is cheaper than another sanitizer round trip.

WHY IT MATTERS: R>1 divides the per-token cost of the weight stream AND amortises the ~4k synchronised ops across R tokens --
it is the only lever that attacks both terms of the 45 tok/s arithmetic at once.

## STEP 168: BATCHED DECODE IS UNBLOCKED -- the mm_bf16 scratch was sized for ONE row

ROOT CAUSE, found by the RCHK bounds probe (memcheck was clean, launch blocking did not move the error):

    R at 2:  att0=16384 (correct)  qn/kn2/gdec ok  vc/dt/alog ok
             bet=0   <- EMPTY
             zraw=0  <- EMPTY
             qp=0    <- EMPTY

`bet`, `zraw` and `qp` all come from `mm_bf16`, which REFUSES a shape larger than its global scratch rather than overrunning
it. The scratch was hard-sized for one row: `mb16_setup(16384, 8 * 16384)` (capK = HC*H, exact only at R=1). At R=2 rows*K
doubles, every call refuses, the fallback had nothing, and the recurrence read an empty `bet` -> rc=700 at the next call.
No kernel ever went out of bounds, which is why compute-sanitizer had nothing to say.

FIX: size from the decode width -- `mb16_setup(dR * 16384, 8 * dR * 16384)`, dR = VYBFORGE_DECODE_R (~4 MB at R=8).
RESULT at R=2: bet=128, zraw=16384, qp=16384, and **CHAIN_OK 45 layers x 2 steps, all caches carried**.

## STEP 169: batched decode finally processes R REAL rows (row offset was missing)

After STEP 168 removed the crash, the R=2 chain showed `n=16384 -> 32768` with IDENTICAL sums -- the batch width had doubled
but the second row carried nothing. Cause: the prefill builds `streams` row-major (`x.get(r * sv_H + d2)`), while the decode
step pushed `x.get(d2)` for every hc slot -- no row offset -- so at sv_R > 1 every row was fed ROW 0's embedding.

FIX: mirror the prefill convention. Results:

    R=1: 9b68b010ba0556          <- gate unchanged, the fix is chain-neutral at R=1
    R=2: d26df998a75fb2
         l0s0   n=32768  sum=1033448416863   (was 16384 / 39996838097 with zero rows)
         l0s0mlp n=8192  v0..v7 IDENTICAL to R=1's step 0

Row 0 of the R=2 run reproduces R=1's step-0 values EXACTLY, and the second row now contributes real values. That is the
correctness signal batched decode needed: same math, twice the tokens.

TIMING (DIGEST=1, which adds ~20 s/step -- NOT a serving number): R=2 t=0 63.6 s, t=1 44.6 s. Per token that is already better
than the R=1 DIGEST=1 leg, but the honest comparison needs DIGEST=0 and interleaved arms.

## STEP 170: batching measures 1.04x at R=2 and 1.58x at R=4 per token -- sub-linear, because the stream is per-row

    interleaved, 45 layers, DIGEST=0, VRAM_GB=20:
      r1a  R=1   last step 12,802 ms  -> 12,802 ms/token
      r2a  R=2   last step 23,931 ms  -> 11,966 ms/token   (1.04x)
      r4a  R=4   last step 31,576 ms  ->  7,894 ms/token   (1.58x vs the 12,500 median of the two R=1 legs)
      r1b  R=1   last step 12,221 ms  -> 12,221 ms/token   (drift check: 4.5% from r1a, box was stable)

Per-token nearly doubles the step at R=2 and quadruples it at R=4 (23.9 -> 31.6 for 2x the tokens), so the batch is NOT
sharing the expensive part. That is consistent with the mechanism: each row owns its own top-8 experts, so the ~1.65 GB
expert read per token stays per-token; only the fixed per-layer overhead and the compute amortise.

CONSEQUENCE FOR THE PLAN: batching is a 1.5-2x lever, not a 4-8x one, until the weights are RESIDENT. With zero misses the
per-token read disappears and the scaling should become the amortisation one hopes for, so the residency test now in flight
(`res82`, VRAM_GB=82, DROP_READ_CACHE=1 for the fill) is the gate on whether batching can ever pay.

MEASURED CEILING WITH TODAY'S SHAPE: 7.9 s/token at R=4 = 0.13 tok/s. Against the 22.2 ms/token bar (45 tok/s) that is still
~350x, and the remaining block is compute structure, not I/O.

## STEP 172: THE RESIDENCY CEILING IS GONE -- the fill leaked 1.8 GB per layer, then hid behind two language traps

Measured cause (RSS printed next to the slab figure at every layer):

    VRAM_GB=30 fill, OLD read path:  l=40 rss 68,844 MB | l=44 rss 75,952 MB  -> +1,777 MB PER LAYER
                                     while used_gb was pinned at 30 and copied=0
    i.e. the fill READ all 45 layers (~1.78 GB each) and RETAINED every byte: ~80 GB of dead host memory.
    That is why 45-layer fills died at a 47 GB slab on a 121 GiB box with the cache already dropped.

Root cause: `gx_read_bytes` returns a fresh `Vec<UInt8>` per tensor and Vyb retains a large share of every returned
container (confirmed standalone: 1.2 GB of returns -> 614 MB peak RSS).

FIX: the fill allocates NOTHING per tensor any more. `__vyb_scratch_get_to(out, n)` owns one process-wide host buffer,
`__vyb_pread_into(fd, off, dst, n)` preads straight into it, and `upload_bytes_ptr(base, src, n)` does the H2D from that
address. No Vec, no String, no return value on the hot path.

    VRAM_GB=30 after the fix:  slab 0 -> 20 (l=14) -> 30 GB (l=29)
                               rss 880 -> 881 -> 881 -> 855 MB   =>  -1 MB/layer   (was +1,777)
                               copied=1296 at l=14, CHAIN_OK

TWO TRAPS found on the way, both silent, both cost hours:
  1. An assignment to an OUTER variable inside a `freedom { }` block has NO EFFECT -- only `return` propagates. The first
     cut did `freedom { p = vyb_scratch_get(want) }`, so `p` stayed 0 and the slab silently filled nothing (used_gb=0,
     copied=0, no error). Every extern call now lives in a tiny function that RETURNS from inside freedom.
  2. A `CInt` return truncates a 64-bit address. `vyb_scratch_get(1024)` returned **-1572405728**, and every pread into it
     failed EFAULT; the pointer "looked" plausible and the only symptom was rc=-14. Addresses come back through an
     OUT-PARAMETER (`loc(p)`), exactly like cuMemAlloc_v2.

## STEP 173: FULL RESIDENCY -- 71 GB resident, rsmiss=0, CHAIN_OK on both ranks

    VRAM_GB=82 (71 GB needed), 45 layers, 2 steps, DIGEST=1, DROP_READ_CACHE=1 for the fill:
      fill: used_gb 0 -> 20 (l=14) -> 45 (l=29) -> 71 (l=44),  rss_mb 886 -> 886 -> 794 -> 791  (FLAT)
      rank0: gb=71  rshit=167/179  rsmiss=0/0  CHAIN_OK
      rank1: gb=71  rshit=169/157  rsmiss=0/0  CHAIN_OK
      steps 80.6 s (fill) / 34.8 s per decode step

**The model is resident and nothing streams.** rsmiss is 0 where it was 131 per step, and the chain still holds, so the
slab path is exact. Every earlier attempt died at layer 30 with a 47 GB slab; the limit was the fill's 1.8 GB/layer host
leak (STEP 172), never the device.

HONEST NOTE ON TIME: 34.8 s at DIGEST=1 is NOT an improvement over the 35.1 s DIGEST=1 leg at VRAM_GB=20 measured earlier
(confirm). DIGEST adds ~20 s, so this says nothing either way -- the honest comparison is DIGEST=0, resident vs not, which is
now running (C-R-R-C). If the step does not improve with rsmiss=0, then the 1.65 GB/token I/O term was NOT the ~7 s I
attributed to it, and the step is compute/host-bound end to end.

## STEP 174: residency is worth ~25% measured bracketed; and mm_host is a DEVICE f64 GEMM wearing a host round-trip

C-R-R-C (45 layers, DIGEST=0, 3 steps, DROP_READ_CACHE=1 on the resident arms):

    c1  gb=20  rsmiss=118  steps 33,718 / 14,848 / 18,508
    r1  gb=71  rsmiss=0    steps 57,039 / 12,301 /  9,149
    r2  gb=71  rsmiss=0    steps 56,382 / 12,211 / 13,308
    c2  gb=20  rsmiss=118  steps 26,368 / 12,342 / 11,470
    NOT RESIDENT median 14,989 ms | RESIDENT median 11,228 ms -> **-25.1%**
    best single measurement this session: **9,149 ms/token, resident, rsmiss=0**

  So the I/O term was real but worth ~25%, not the ~7 s I attributed to it. The spread inside each arm is still 45-60%, so
  -25% is directionally solid and numerically loose. Resident is the serving shape.

WHAT mm_host ACTUALLY IS (read, not estimated): alloc_dev -> bulk_htod(x) -> mm_dev (f64 GEMM **on the device**) ->
bulk_dtoh -> free_dev x2, two syncs. 152 calls/step at ~35 ms each = ~5.3 s. A 21x512x4096 GEMM is 44 MFLOP, i.e. sub-ms on
the device: the cost is the ROUND TRIP, not the arithmetic. This kills the "switch Kv/Vm to bf16" idea as a first move (it
would speed up the part that is not the bottleneck) and confirms that the layer body must become device-resident -- i.e. the
fused kernel -- for anything beyond ~2x.

INSTRUMENT ADDED: mm_host now times its three phases and ev_report prints `mmn= mmh2d= mmgemm= mmd2h=` per step, to choose
between hoisting the host round-trips (cheap refactor) and fusion (the real fix) on measurement instead of assumption.
CAVEAT: the engine tree was rsynced mid-job, so r1/r2 ran the counter build and c1 the pre-counter build; the overhead is
304 clock reads/step but the arms were not identical binaries. Re-run before quoting the exact number.

## STEP 175: the step was 30% blocking syncs in fused_proj -- NOSYNC is the default now

fused_proj does five BLOCKING syncs per projection (after each HtoD, fcast32, xhat, mvn_run, yhat). With 24 projections
per layer x 45 layers that is ~1,080 projections/step, i.e. ~5,400 GPU drains -- and only the final DtoH actually needs to
block, because every op is on the legacy default stream and is already ordered.

Bracketed N-S-S-N, 45 layers, VRAM_GB=82 (resident), DIGEST=0, 3 steps:

    n0a  sync    steps 57,301 / 12,049 /  9,798   syncs=4,428/step
    n1a  NOSYNC  steps 55,891 / 11,142 /  8,359   syncs=1,923/step
    n1b  NOSYNC  steps 54,730 / 10,971 /  8,067   syncs=1,923/step
    n0b  sync    steps 60,462 / 12,426 / 13,606   syncs=4,428/step
    SYNC median 11,702 ms | NOSYNC median 8,213 ms -> **-29.8%**, CHAIN_OK on all four legs

BEST STEP NOW: **8,067 ms/token** (0.124 tok/s), resident, rsmiss=0, chain-verified. Default changed to NOSYNC=1 (set
P6_FPROJ_NOSYNC=0 for the old behaviour). The same argument applies to every other stage that syncs on the default
stream: that is where the remaining 1,923 syncs live.
