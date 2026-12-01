# Performance intervention ledger — GLM-5.3 Flash TP=2

Base commit: 0bd7d5d; intervention commits: 6b6f5e1 and 7212f92. Worktree has concurrent engine/kernel diagnostics; preserve unrelated changes.

## Measurement basis and prior figures

- Target system: lefty + righty, GLM-5.3 Flash EXL3 4bpw, 45 layers. Rates below are single-stream teacher-forced decode; speculation and aggregate throughput are separate.
- Historical ledger best: 8,067 ms/step, chain `9b68b010`, BF16 attention/cache on, resident weights, `rsmiss=0`. Raw logs recovered in n1b. Rank 0 steps 1/2 took 10,971/8,067 ms and rank 1 took 10,944/8,066 ms. The 9,011 ms sample was m1b step 2 (rank 1 9,028 ms). Recent two-step runs end at step 1. Compare matching step indices.
- The “~1,000 ms/token” notes in `HANDOFF_GLM_5.3_PORT.md` refer to MTP staging/build per layer, not a full-model token.
- `doc/PORT-PLAN-GLM53-TF-DECODE.md` TensorFold 11.4–14.4 ms includes speculative decode; its aggregate multi-stream rate is not directly comparable.

## Findings and retained changes

1. **Gate dump overhead explained the 400-second reports.** `tp_pair.sh` defaults `SERVE_DUMP=1`. It writes per-layer verification arrays through `dump_to()`; `SEC ioF2` averaged ~7.0 s for each of 90 layer-steps in `fix_rssprobe` (about 631 s total). Those reports also inflated DSA MLA timers from ~1 ms to ~4 s. Do not use dump-on gate wall time as serving throughput.
2. **Serving mode baseline after removing per-layer allocator scans:** `P6_FPROJ_NOSYNC=1`, `P6_MOE_BATCH=0`, `P6_BF16_ATTN=1`, `P6_BFCACHE_GB=12`, eager `VRAM_GB=82`, `VRAM_OD=0`, `rsmiss=0`, `SERVE_DUMP=0`, `DIGEST=0`, `IDX_REFRESH=0`. `artifacts/tp2/serve_rss0` steady step: 10,110 ms rank 0 / 10,126 ms rank 1. Repeat `artifacts/tp2/serve_rss0_repeat`: 14,825 / 14,961 ms. Both were 45 layers x 2 decode steps. The spread shows material run-to-run variance; both are faster than the same-config stats-on `serve_idx0` (18,625 / 18,652 ms). Those samples used the 12 GB cache budget, which is now known to be fidelity-lossy and slower: **the serving budget is `P6_BFCACHE_GB=16`** (hash-gated, see the cache-budget section), and its steady sample is 9.70 s.
3. **Per-layer RSS allocator dump removed from `rss_mb()`.** `vyb_str_stats()` scanned and printed allocator state on every layer RSS sample. Removing it completed the full eager 45x2 run in `artifacts/tp2/fix_rssprobe`: both ranks hash `bfa1dce468c33f6cf5e6eba405ef48a7`. NOTE that hash is a 12 GB-budget run and is therefore NOT the reference hash (12 GB refusals shift rounding, see the cache-budget section); the hash-gated equivalent is `9b68b010…` at 16 GB. The explicit end-of-step allocator report remains. This source change is retained; the serving A/B suggests a 20–46% gain, with the exact gain still noisy.
4. **Existing event probe forwarding fixed:** `tp_pair.sh` now forwards `P6_EVT` (already supported by `tp_rank.sh`). Verified `TP_RANK_ENV evt=1` on both ranks. `artifacts/tp2/serve_evt_forwarded` measured t1 at 12,684 / 12,734 ms with events enabled; per-rank expert xhat/matvec/yhat device event totals were ~9/219/7 ms and ~8/174/6 ms. Thus the expert kernel group is under 2% of the step; block-size tuning is not the current priority. Event mode is for attribution, not a throughput number.
5. **No benefit from `IDX_REFRESH=0` was isolated.** It is an existing flag and was not changed as a default. The older 8-second ledger figure is not reproduced under the current same-context, eager serving command.
6. **Optional batch MoE is not production:** `P6_MOE_BATCH=1` produced NaNs. Default `P6_MOE_BATCH=0` remains active. The staged `_e_stage` kernel is isolated. Restored production kernel source validates with `PTX validated by ptxas (sm_86)`.

## Where the remaining time is, and why the next step is a project rather than a patch

Fast-leg serving decomposition (7,667 ms step), after the three wins above:

| term | per step | note |
|---|---|---|
| KDA `proj` (34 layers) | ~1,670 ms | `mix` + `qkv` + `tail`; `qkvB` inner 1,047 of it |
| `MOE2 experts` (42 layers) | ~1,700 ms | of which `moekern proj` ~740 and the rest staging |
| `MOE2 shared` (42 layers) | ~1,400 ms | mostly overlapped with the collective now |
| `moestage pre` (42 layers) | ~1,100-1,700 ms | prelude `p1` ~500 after the handle caching |
| `MOE2 router` (42 layers) | ~780 ms | prelude + rms + hc_glue + router proper |
| collective wait | 300-4,700 ms | overlapped up to the shared block; rest is peer skew |
| attention `rec`/`out` + DSA | ~700 ms | |

Every remaining large term is host-side per-layer staging, and the measured copy-class wins are exhausted
(conv ring 2.2 ms/layer, buffer churn neutral, handle reloads −390 ms/step). The next real step is moving that
staging to the device — the dynamic-route kernels in `native/kernels/exl3mv.vyb` (`exl3xhat_dyn`/`exl3yhat_dyn`,
which read the expert id from device memory instead of a host-built pointer table) plus the graph-capture module
in `native/host/graph_exl3.vyb`. Both are committed but **ungated**: no chain run has exercised them. That work
is a project with its own gate, not a patch, and it should start by making one layer's expert path run entirely
from device state and comparing that layer's digest against the current path.

## Current bottleneck and next action


Serving is quoted as a median over legs, not a best sample: after the overlap, the module-handle caching and the
conv-ring slices, serving legs at 16 GB measured 6,656 / 7,386 / 7,667 / 7,781 / 8,024 / 8,231 / 8,232 / 8,309 /
8,703 ms with occasional collective-mode legs (10,101 / 11,691 / 11,990). Best recorded step 6,656 ms, fast
cluster median ~7,900 ms, about 0.12-0.15 tok/s, versus 22.22 ms for 45 tok/s and 11.11 ms for 90 tok/s. DSA `ph=mix` is ~0.5–1.7 s total across the 11 DSA layers; MLA is ~1 ms/layer with dumps disabled. The outer attention and FFN timers cover 95.7%/95.5% of serve_rss0 step 1 on ranks 0/1 (4,839+4,840 ms and 4,610+5,065 ms); the next section mines the existing stamps inside those two windows. Event probe totals show expert matvec is too small to explain the gap. Do not launch another pair job while `/tmp/vybforge_tppair.lock` is held.

### Inside the step: where the 10.1 s actually goes (step 1, rank 0, serve_rss0)

Mined from the existing per-layer stamps in `artifacts/tp2/serve_rss0/rank0.log`, step 1 (the slice from
`SEC STEP t=0` to `SEC STEP t=1`; a step's layer lines sit between its own two step prints). No new
instrumentation, no new GPU time. Windows that overlap are named as such rather than added together.

- `SEC LAYER` attn 4,839 ms (47.9% of 10,110) + ffn 4,840 ms (47.9%) leaves **431 ms (4.3%)** outside the
  two outer windows — consistent with the 95.7%/95.5% coverage recorded above.
- FFN, partitioned by `SEC_MOE2` over the 42 MoE layers (the 3 dense layers are the rest): router window
  1,489 / experts 1,978 / shared expert 954 / combine+hc 45, total 4,466 ms (92% of the FFN window).
- The router *window* is not router arithmetic. Its own stamps split it p1 1,021 / p2 137 / p3 84 /
  p4 247 ms, and the code defines p4 as the router proper. So router math is 247 ms (5.9 ms/layer) and
  **p1 — the per-call prelude: function-entry handle/env setup, post_ln residency, the two reads — is
  1,021 ms, i.e. 24.3 ms/layer and 10% of the whole step.** That is host work repeated once per layer that
  the model does not need repeated; it is the cheapest thing on this list to attack.
- Attention: the KDA branch's `proj` window is the largest bucket at 2,693 ms over 34 layers (79 ms/layer,
  26.6% of the step), then `rec` 707, `out` 158. The DSA branch is small (`p2attn dsa` 221,
  `p2dsa` 1,053 across 44 prints).
- Expert compute: `experts` 1,978 ms (19.6%), with `moestage pre` 1,926 and `moestage loop` 1,422 inside
  that phase — the pre figures are host staging (dequantise + HtoD), and the P6_EVT device totals (~9/219/7
  ms for xhat/matvec/yhat) say the kernels themselves are under 2% of the step. So "experts" is a staging
  cost, not a matvec cost, which matches the earlier event-probe conclusion.

Priority by measured time, all in one step: KDA projection 2,693 > expert staging+compute 1,978 > per-layer
prelude 1,021 > shared expert 954 > KDA recurrence 707. The 11.1 ms target therefore needs the projection
window and the prelude cut, not more expert-kernel tuning.

Neither rank is a straggler, measured the same way. Per-layer attn+ffn totals on step 1 agree to 4 ms across
all 45 layers (rank0 9,679 vs rank1 9,675 of 10,110/10,126). The individual windows differ the other way
round — rank0's attention is 229 ms larger in total, rank1's FFN 225 ms larger — with the biggest per-layer
splits at layers 44 (-136/+130), 33 (+103/-149) and 40 (+79/-82). That is the phase boundary moving: the
collective completes on one side of the attn/ffn stamp or the other, so the same wait is billed to attention
on one rank and to the FFN on its peer. Read per-layer windows across ranks with that in mind; only the sum
is comparable.

### Per-layer host staging is the bulk of the step (refined on a fast arm, 9,189 ms)

The same mining on `abmb_A_1_133627` (moebatch=0, step 9,189 ms, attn 4,331 + ffn 4,345) resolves the
staging question the earlier table left open. The windows nest, so these are read as partitions of their
parent, not summed across parents:

- KDA layers (34): `ATTN2 proj` 2,104 = `mix` 1,371 + `qkv` 217 + `tail` 516. Inside `mix`, `mixRms`
  1,212 is the layer-entry stage — and `SEC p2kda` confirms it at 1,172 (34.5 ms/layer), which the code
  describes as deq of `d_fnA` plus the base/scale/dt/alog slices. The `SEC qkvB` block is another
  1,445 ms (42.5 ms/layer). So the host stage at KDA layer entry, plus the block before the projection
  GEMMs, is ~2.6 s/step.
- DSA layers (11): `p2dsa mx1` 822 (74.7 ms/layer) is documented at the stamp site as per-layer cache
  copies + `res_get_host` + the `hc_ffn_fn` deq — the same class of work. `p2dsa` totals 1,088 and
  `p2attn dsa` 282.
- FFN: `moestage pre` 2,005 (47.7 ms/layer) with `p1` 1,194 of it (the prelude: handle/env setup, post_ln
  residency, two reads), `p4` (router proper) 216, `moekern loop` 1,365, `share` 518, `p2/p3` 241.

Adding the four host-staging terms — KDA entry 1,172 + DSA entry 822 + FFN prelude 1,194 + MoE staging
2,005 = **5,193 ms, 56% of a 9.2 s step** — versus expert kernels (event probe <2%) and router arithmetic
(216 ms). That is the shape of the problem: this engine is host-bound at layer granularity, so tuning
kernels or the collective cannot reach 11 ms/token. The levers are (a) stop redoing per-layer work —
handle resolution, small-tensor deq, cache copies — and (b) move the staged work to the device.

Cross-check on the slower leg: `serve_rss0` gave the same shape (prelude 1,021, moestage pre 1,926,
proj 2,693 over 34 layers) at a 10.1 s step, so this is not a property of one run.

### The slow mode is still unexplained — and the first sampler was too coarse

Ten legs of GPU telemetry (every 2 s on both nodes) show no throttle signature: `temp_max` 45-48 C on both
Spark, and `sm_clk_min` 208 MHz is the IDLE clock the sampler catches during staging, not a dip under load.
But the sampler is also not evidence of the absence of throttling: `power_max` never exceeded 9.4 W in a leg
where 82 GB is written to VRAM and 45 layers run, so a 2 s poll almost never lands inside the ~1 s of
compute per leg. Treat the telemetry as "no thermal event visible", not "throttling excluded".

A 1 s sampler on a matched fast/slow pair does exclude it. `abmb_A_1_182015` at 9,308 ms and
`abmb_A_2_183122` at 12,463 ms ran with per-second GPU sampling: SM clock stayed at 2,405-2,509 MHz in BOTH
legs, temperature 45-47 C in both, power 15-17 W in both. What differs is not the GPU at all — it is
uniform inflation of the work, on both ranks and both windows:

| leg | rank0 attn/ffn | rank1 attn/ffn | rd_bytes r0/r1 |
|---|---|---|---|
| A_1 9,308 ms | 4,215 / 4,614 | 3,342 / 5,480 | 135.0 / 129.2 GB |
| A_2 12,463 ms | 5,573 / 6,263 | 4,045 / 7,806 | 134.8 / 129.2 GB |

Same bytes read, same clocks, both ranks slower: so the extra ~1.3-2.3 s per rank is not GPU DVFS, not
thermal, not a straggler peer, and not extra work. `syncMs` moves in both directions (rank0 341 -> 235,
rank1 2,029 -> 3,597), so it is not a sync stall either.

That leaves host CPU time or the memory subsystem, which is what `scripts/node_probe.sh` now samples once a
second per node: `glm_serve` utime+stime, `Cached`, `Dirty`, `pgmajfault`, checkpoint-device read sectors and
process count, on the same timeline as the GPU lines. The discriminator is the CPU-tick delta against wall
time: same ticks with longer wall means the process was descheduled or waiting; ~30% more ticks for the same
work means slower instruction throughput (CPU clock, SMT/neighbour contention, or a slower memory path).

### CORRECTION: the decode step does no device I/O — the SSD claim was an artefact

I got the previous section wrong and this is the measurement that shows it. Adding a gated epoch stamp on
the step boundary (`WALLSTEP`, `VYBFORGE_WALL=1`) lets the probe's 1 s disk series be cut at the actual step
boundaries instead of averaged over the engine window:

| leg | step 0 (prefill/fill) | step 1 (decode) | device reads in step 1 | engine GXREAD delta in step 1 |
|---|---|---|---|---|
| abmb_A_1_201746 | 56,727 ms, 133.81 GB read over 301 s | 12,604 ms | **0.00 GB over 12 s** | 2.4 MB (135 reads) |
| abmb_B_1_202330 | 54,045 ms, 133.74 GB read over 301 s | 9,344 ms | **0.02 GB over 9 s** | 2.4 MB (135 reads) |

So: **all 134 GB is the checkpoint streaming in step 0** (~445 MB/s, ~5 minutes per run), and the decode step
reads essentially nothing — neither physically nor through the engine's own counter. The previous section's
monotone "read rate vs step time" correlation was measured over a window dominated by step 0, so it
correlated fill speed with step time, not step I/O with step time. Retracted; the numbers in that table are
real but they describe the fill, not the step. Residency works for the decode: the 4.2 GB/token expert
traffic is served from VRAM/cache, which is why the step shows no reads at all.

What the same windows do show, measured inside step 1 only:

| leg | step 1 | lefty CPU | lefty SM% | righty CPU | righty SM% |
|---|---|---|---|---|---|
| A_1_201746 | 12,604 ms | 15.97 core-s (1.33 cores) | 45.1% | 11.29 core-s (0.94 cores) | 5.5% |
| B_1_202330 | 9,344 ms | 9.30 core-s (1.03 cores) | 23.1% | 8.34 core-s (0.93 cores) | 15.5% |

Righty's CPU scales exactly with the step (1.35x on both), i.e. constant ~0.93 cores of host work. Lefty does
not: the slow leg burns 1.72x the CPU while only 1.35x slower, and its SM utilisation doubles. More CPU for
the same work at the same wall-clock ratio is the signature of **spinning** (a poll/retry loop whose CPU time
inflates while making no progress), not of slower instructions — which is consistent with the earlier
observation that the two ranks inflate different windows (rank0's attention vs rank1's FFN) around a
collective.

### Found it: the spread is the per-layer expert collective — and it is ~27% of a step

`SEC_TPRED` (already in the engine: htod / allreduce / dtoh / total for the per-layer expert-output reduce at
`glm_engine:6745`) cuts the step cleanly. Subtracting the 42 per-layer collectives from step 1 leaves the
non-collective work:

| leg | step 1 | allreduce (42 layers) | share | step − collective |
|---|---|---|---|---|
| abmb_B_2_204932 | 9,793 ms | 118 ms | 1.2% | 9,675 ms |
| abmb_A_2_204358 | 8,755 ms | 318 ms | 3.6% | 8,437 ms |
| abmb_B_1_202330 | 9,344 ms | 1,572 ms | 16.8% | 7,772 ms |
| abmb_A_1_203228 | 8,935 ms | 1,965 ms | 22.0% | 6,970 ms |
| abmb_B_1_203807 | 12,402 ms | 3,825 ms | 30.8% | 8,577 ms |
| abmb_A_1_201746 | 12,604 ms | 4,693 ms | 37.2% | 7,911 ms |

Across the six legs: **corr(step, collective) = 0.873 and corr(step, work) = 0.139.** The step tracks the
collective and not the work. Work sits at 8,224 ms mean (sd 911, range 6,970-9,675); the collective sits at
2,082 ms mean (sd 1,849, range 118-4,693). So the collective is both the correlated term and the single
largest varying one — and it is not only variance: **on average it is 2,082 ms, ~20% of a step**, for 42
reduces of a 32 KB f64 vector per step. That is 2.8 ms per layer in the best leg and 112 ms in the worst: a
peer-arrival/transport wait, not payload.

### The prelude was partly module reloads: p1 −44%, and a correction to my own commit message

`load_fn()` re-reads the PTX and calls `cuModuleLoadData` on every call, and the fused-decode setup block
called it ten times per layer per step. Those handles never change, so they are now `share(all)` globals
loaded once and reused (`glm_engine:972`, lazy on first use):

| window | before (4 legs) | after (3 legs) |
|---|---|---|
| `SEC moestage p1` (prelude) | 976 / 858 / 834 / 874 ms | 687 / 460 / 339 ms |

p1 falls from ~885 ms to ~495 ms per step, about **−390 ms (−44%)**. That is real and it is mechanism-level
measured, but I have to correct the commit message that introduced it: I wrote that the ten module loads were
"most of the p1 prelude" and expected ~1.1 s. They are about 40% of it — a 162 KB PTX is cheap enough that the
driver appears to reuse the compiled module, leaving only the file read plus `cuModuleLoadData` bookkeeping at
~0.6 ms per call. The change is still worth keeping (free, arithmetic-neutral), it just is not the second I
thought it was.

Two things this also clarified, both visible in the same legs:

- The step-time effect is smaller than the p1 effect, because the residual variance is still there: the two
  fastest legs ever recorded came after this change (`abmb_A_2_221105` 7,667 ms, `abmb_B_1_220523` 7,781 ms)
  but a 10,101 ms leg sits in the same set.
- There are **two** slow modes, not one. The 10,101 ms leg has `ar` 1,338 (collective) **and** p1 687; the
  11,990 ms leg has `ar` 166 but `moestage pre` 2,845 — i.e. its staging itself inflated. So the collective
  explains the variance when `ar` is large, and something in the host staging path explains it when `pre` is
  large. The overlap fixed the first; the second is untouched. The per-leg GPU telemetry agrees: that 11,990
  ms leg is the only one whose lefty peak utilisation fell to **29%** (96% on every other leg), i.e. the GPU
  was waiting on the host rather than the reverse. Use peak `sm%` as the discriminator between the two modes.

Gate on the same tree: `fbdgate1` and `fbdgate2` (DIGEST=1, bfgb=16, nosync=1, idx=0) both hash
**9b68b010 on both ranks**, so the module-handle caching is arithmetically invisible as intended — that is two
independent verifications on the final code, not one.

Gate-mode step time, though, is 22,795 / 29,635 ms across those two runs (and 31,000 / 31,110 / 32,929 across
the earlier ones). **The missing 8 s is the step prologue, and `SEC STEP` does not include it**: `fbdgate1`
prints `SEC steppre 11688` immediately before the layers and `SEC steplayers 22789`, and its `SEC STEP t=1`
reads 22,795 — i.e. step == layers, with 11,688 ms of per-token prologue outside the reported step. The same
pair in `tpred_overlap1` is prologue 19,420 / layers 31,104. Serving legs print no `steppre` line at all and
have step == layers to within 2 ms (7,667 vs 7,665), so the prologue is a gate-mode-only cost — consistent with
its description in the source ("resident-cache bookkeeping and the long-lived String refresh") which is what
digest-on runs do differently.

Consequence, recorded so nobody re-derives it: gate-mode `SEC STEP` values are **not** performance numbers,
and gate-vs-gate step comparisons carry an 8-19 s term that is not in the step at all. The p1 (−390 ms) and
collective (−1,506 ms) results are unaffected — both are measured inside the layers — but any future gate
timing must quote `steppre` alongside `step`.




### KDA conv ring: element-wise copies → bulk slices

The 40 ms/layer `qkvB` window is only ~6 ms of matvec (`ATTN2 qkv`); the rest is host copying around the conv
ring. Six of those loops are now `slice()` copies — three ring copy-ins (`nring = 3 x heads x kd`) and the
three q/k/v splits — the same conversion STEP 138 already made for the neighbouring vectors. The copy-back
loops stay element-wise (no bulk set-range in this runtime).

| | before | after |
|---|---|---|
| `SEC qkvB` per step | 1,152 / 1,291 / 1,342 ms | 1,047 ms |
| serving A legs | 8,024 / 8,703 ms | **6,656 / 7,386 ms** |
| chain md5 (`fbdgate3`, DIGEST=1) | — | **9b68b010 on both ranks** |

The 6,656 ms leg is the fastest decode step recorded on this rig. The honesty caveat is the n: two legs on
each side, and the batched arm in the same run went the other way (8,459 / 8,665 vs 7,457 / 8,299 before),
which is the slow mode moving rather than the change. What is not noisy is `SEC qkvB` and the gate hash: the
window is 100-300 ms smaller on the leg measured after, and arithmetic is untouched.

### Measured and cancelled: the conv ring rewrite, and what the qkvB remainder actually is

The next planned change was to make `conv1_step` write its ring shift in place (signature change) to kill the
copy-backs. Stamping the two halves first — `SEC qkvB` now prints `conv=` and `copy=` — killed the idea:

| per layer | value |
|---|---|
| `qkvB` total | 37.6 ms |
| three `conv1_step` calls | **1.9 ms** |
| ring copy-backs + ringQ/K/V writes | **0.3 ms** |

So the copies are 2.2 ms/layer of 37.6, and the ring rewrite would have risked the most sensitive recurrence in
the engine (the KDA delta rule) to recover ~100 ms/step. Cancelled on measurement, not on taste. A second leg
confirms the split is stable: copy 0.3 and 0.4 ms/layer, conv 1.9 and 4.5 ms/layer — i.e. ~15-18 ms/step for
the copy-backs in total. The remaining ~35 ms/layer is the KDA gate/beta matvecs (`bet` via `mm_host`,
`fa`/`fraw`/`ga`/`zraw`) plus `l2_rows`, which is real arithmetic and data movement rather than copying.

That same pair also settles the arm question for the slow mode: A ran 11,691 ms with `ar` 4,482 while B, in the
same pair on the same config, ran 7,609 ms with `ar` 740. A leg's speed is a property of the leg, not of the
batching knob — which is why every A/B here is paired and why a single unpaired comparison would have been
worthless.


What that A leg also bounds is the overlap: at `ar` 4,482 the wait still showed through, because the overlap
hides it only up to the length of the shared-expert block (~0.9-1.5 s). Hiding more needs the reduce in flight
across a layer boundary — and that is blocked by the engine's stream model, not by effort:

- every kernel goes through `tensor.launch1`, which calls `cuLaunchKernel(..., stream = 0, ...)`, and `sync()`
  is `cuCtxSynchronize()` (device-wide);
- `ncclAllReduce` is also called with stream 0.

Stream handle 0 is the **legacy NULL stream**, which CUDA defines as synchronising with every other stream.
A second stream would therefore serialise against the layer body anyway — a stream-plus-event rewrite would buy
nothing without first moving every launch off stream 0 (a `native/tensor` change affecting the whole engine,
with its own gate). Nothing in the Vyb build sets per-thread default-stream mode, and passing
`CU_STREAM_PER_THREAD` instead of 0 would have to be done at every call site.

So the honest remaining lever on the correlated term is not more overlap: it is **peer symmetry**. The wait
exists because one rank arrives late, and both ranks run identical work, so the lateness comes from the host
path's own variance — the second slow mode (`moestage pre` inflating, peak `sm%` 29%). Kill the host skew and
the collective wait shrinks with it. That reframes the next work: make the host path deterministic rather than
hide the wait it creates.


### Measured and kept-neutral: caching the fused-decode work buffers

The setup block allocated ten device buffers (≈21 MB) and freed them on every layer of every step. They are now
cached module-level (`FD_*`) because their sizes depend only on `R`:

| | gate3 (before) | gate4 (after) |
|---|---|---|
| `SEC moestage pre` | 2,449 ms | 2,409 ms |
| `SEC moestage p1` | 1,101 ms | 1,042 ms |
| chain md5 | 9b68b010 | **9b68b010** |

Neutral within noise. `cuMemAlloc_v2` of 21 MB is cheap — the driver serves it from its own pool — so the churn
was never the cost it looked like. Kept because it is correct and gate-verified (it removes a per-layer alloc
that could bite under memory pressure), but recorded as **no measured gain**, not as a win.

### The overlap works: 1.5 s of collective wait removed, hash unchanged

`tpred_overlap1` is the same config as `gate16serv` (digest=1, bfgb=16, nosync=1, idx=0, moebatch=0) with the
reduce launched before the shared-expert GEMMs instead of after them:

| | gate16serv (before) | tpred_overlap1 (after) |
|---|---|---|
| step 1 | 32,929 ms | **31,110 ms (−1,819, −5.5%)** |
| allreduce wait (42 layers) | 1,829 ms | **323 ms (−1,506, −82%)** |
| worst single layer | 1,490 ms | **32 ms** |
| `SEC_MOE2 shared` window | 2,198 ms | 612 ms |
| chain md5, both ranks | 9b68b010… | **9b68b010…** |

The mechanism is visible in the windows: the wait that used to sit between the shared-expert block and the
combine is now absorbed by that block, so the `shared` window drops by roughly the same amount the wait lost.
Arithmetic is untouched — both ranks still hash the reference chain, so this is a scheduling change only.

Why it works despite everything running on stream 0: the shared-expert GEMMs are host-driven `mm_bf16` /
dequantise work, so the host has real work to do while the collective is in flight, and the GPU side is
already the smaller part of this engine's step. The remaining wait (323 ms, 7.7 ms/layer, max 32 ms) is the
floor of the exchange itself rather than a peer-arrival stall.

Not yet done: the same measurement in serving mode (digest off). The saving there is bounded by the shared
block, which was 954 ms/step in the serving decomposition, so expect up to ~1 s rather than 1.5 s.

Serving mode, before vs after, same config (45 layers, 2 steps, digest off, 16 GB bf16 cache), using only
legs measured on each side:

| arm | before the change | after the change |
|---|---|---|
| A (moebatch=0) | n=3: 8,755 / 8,935 / 12,604 — median 8,935, sd 2,172 | n=4: 8,231 / 8,232 / 8,309 / 8,603 — median **8,270**, sd **176** |
| B (moebatch=1) | n=3: 9,344 / 9,793 / 12,402 — median 9,793 | n=3: 7,562 / 8,157 / 9,252 — median 8,157 |

Median serving step falls **8,935 -> 8,270 ms (−7.4%)** on the arm that matters, and — more telling — the
spread collapses from 8,755-12,604 (44% of the median) to 8,231-8,603 (4.5%). That is what removing the
correlated term should look like: the tight cluster is the same work every time, which is exactly the
`corr(step, collective) = 0.873` claim made mechanical. Small n on the "before" side is stated rather than
smoothed; the spread collapse is the stronger evidence than the 7% median.

The batched arm improved too (median 9,793 -> 8,157) even though its reduce site (`glm_engine:4804`) was not
moved, which is a reminder that the earlier 12,715 ms B leg was the old slow mode, not the batched path.




Two levers, now cleanly separated and both quantified — the first one is now implemented:

1. **The collective (0.3-4.7 s/step).** Each layer does htod -> ncclAllReduce -> sync -> dtoh, serialised
   inside the layer body. Even the best leg pays 318 ms for 42 of them. Overlapping the reduce for layer n
   with the compute of layer n+1, or dropping the per-layer host round trip, attacks both the 27% mean and
   the whole spread at once. This is the single largest addressable item found so far.
2. **The host-work floor (6.9-8.5 s/step).** Per-layer staging as decomposed earlier (KDA entry 1,172, DSA
   mx1 822, FFN prelude 1,194, MoE staging 2,005). Getting under ~8 s requires cutting that work, not tuning
   the reduce.

Note for whoever reads the attention code next: `asplit=0` in every production config, so the attention
exchange (`tp_share_rows` at the two glm_serve call sites, now timed) never runs — attention is replicated on
both ranks and the only per-layer collective is the expert reduce above.


Separately, step 0 IS storage-bound: 134 GB at ~445 MB/s, consistently ~5 minutes per leg. That is why every
measurement on this rig costs minutes of wall clock, and it is worth its own attack (resume/keep the slab
between runs) purely to make iteration cheaper — but it does not gate decode throughput, and treating it as
the decode bottleneck is the mistake corrected above.




### Batched MoE: association-equivalent, ~25% off the FFN window, still not default

`gate16mb1` (moebatch=1, digest=1, SERVE_DUMP=0, bfgb=16, nosync=1, idx=0) is the first hash-gated batched
run; `gate16serv` is its exact control (identical except moebatch=0).

- Fidelity: both ranks hash `1e0a4135e4e93d36392da3c185b63205` — consistent between ranks, but NOT the
  reference `9b68b010…`. The numeric deviation is at most **4.4e-14 relative over 37 of 90 aggregate rows**
  (worst l23s1), i.e. summation-association level, well inside the 1e-9 chain tolerance this gate documents
  for splits of the same arithmetic. So the batched path is association-equivalent, not bit-identical —
  which is a different and much smaller class than the 12 GB cache deviation (1.0e-6, a precision-path
  change). Quote it that way; never as "matches the reference".
- Speed, gate mode (digest on, so not a serving number): FFN window 5,533 ms vs 7,384 ms (-25%), and
  `SEC_MOE2` total 4,939 vs 6,782; inside it `moestage loop` 961 vs 1,405 while host `pre` barely moves
  (2,956 vs 3,023). The step totals do not follow (32.8 vs 32.9 s) because digest overhead dominates
  outside the layer windows.
- Speed, serving mode: interleaved A/B at 16 GB. The n=3 run (`REPS=3`) gave A 9,189 / 12,235 / 9,167 and B
  8,420 / 12,562 / 8,466 — median 9,189 → 8,466, −7.9%. **That did not replicate at n=5** (`REPS=5`,
  `abmb_*_4/*_5`): A 10,247 / 8,311 / 7,567 / 9,616 / 10,005 (median 9,616, mean 9,149, sd 1,158) versus B
  9,407 / 9,650 / 8,791 / 8,591 / 9,488 (median 9,407, mean 9,185, sd 465). Paired by repetition the deltas
  are −840, +1,339, +1,224, −1,025, −517 ms: mean **+36 ms in B's favour (i.e. B marginally slower)**, 3 of 5
  pairs faster, and the 95% CI on the paired mean is **−1,394 … +1,466 ms (±15%)**. So there is no measurable
  batching speedup at this sample size — the n=3 result was noise, and the within-arm spread of 27-35%
  (7,567 to 10,247 on the A arm alone) is the dominant feature of every measurement on this rig.
- Every leg in both runs was `CHAIN_OK` on both ranks, and every B leg declined the same layer
  (`MOEB_E0`/`MOEB_REFUSE` ekey=101088) with no `MOEB_ACCNAN` or `MOEB_PROBE1` — 13 clean 45-layer attempts
  at moebatch=1 now, the fault still unreproduced rather than fixed. Two further 2-rep sets: A 10,807 / 8,372
  vs B 9,834 / 8,485 (deltas −973, +113) and A 9,843 / 8,081 vs B 8,915 / 9,167 (−928, +1,086). Pooled across
  all nine paired legs the mean delta is **−58 ms (B marginally faster), 5 of 9 in B's favour** — the same
  null result, now at n=9.
- The A arm also shows 9,167 and 9,189 ms at moebatch=0, which supersedes the earlier framing that 9.70 s
  (`serve_cache16a`) was "the best sample": the same config spans 9.17-12.24 s across legs, so quote
  medians with the leg list, never the minimum. The slow mode appears in both arms and is not the knob
  under test.
- Why it stays OFF by default even though the speed is real: the intermittent NaN has not been reproduced in
  eight 45-layer attempts since the 2026-11-29 cluster, but "not reproduced" is not "fixed" (see
  `doc/RT-NAN-FINDING.md`); and one layer is given to the per-expert path on every run by construction
  (layer 39's top-8 is all-odd under `stp=2`, so rank 0 owns none of it — `MOEB_E0` + `MOEB_REFUSE
  ekey=101088`). So the measured -8% is a lower bound on a complete implementation, and it is not yet a
  number to default on.
- Verdict after n=5: no measurable step-time benefit, so it does not get promoted on speed. The gate-mode
  FFN window (-25%) is real and measured, but it does not survive into the step because the FFN is less than
  half of it and the host-staging terms above are untouched by batching. The case for finishing the batched
  path is now "it removes 1.4 s of expert-loop time that would otherwise grow", not "it is 8% faster".

### Cache budget and fidelity investigation (checkout bcd51c7)

**Resolved: the 12 GB bf16 cache budget was the fidelity deviation, and 16 GB reproduces the historical gate exactly.**

- `gate16ref` (nosync=0, idx_refresh=1, digest=1, SERVE_DUMP=0, `P6_BFCACHE_GB=16`, VRAM_GB=82, local `GX_DIR`) hashes `9b68b010ba055641bc5af083c1086196` on BOTH ranks, 286 lines, `CHAIN_OK` 45 layers x 2 steps — identical to `artifacts/tp2/nosyncgate`. Its environment is the reference environment knob for knob, so this is a controlled reproduction, not a nearby configuration.
- `gate16serv` repeats it with the retained serving flags (nosync=1, idx_refresh=0): same hash on both ranks and zero differing aggregate rows. The no-sync and no-idx-refresh defaults are therefore arithmetic-neutral, which makes serving-mode numbers gateable by chain hash.
- Mechanism, from the counters: `SEC BDSTAT ... budget=` counts bf16-cache refusals. At 12 GB it reaches 78 per run with `BF16_USED` saturating at 11/12 GB; at 16 GB it is 0 with 13/16 GB used. A refusal sends that tensor down the dequantise path, which rounds differently. `fix_rssprobe` (12 GB) differs from the reference on exactly 10 rows — layers 40–44, both steps — by at most 1.0e-6 relative (worst l44s0 1.02e-06). Not a split error; a budget-induced rounding difference, and it disqualifies gate runs at 12 GB.
- Gate-mode timings (digest on, dump off, so not serving numbers): `gate16ref` 63,131/63,491 ms step 0 and 31,000/30,951 ms step 1; `gate16serv` 78,907/79,105 and 32,929/32,903.
- 16 GB serving sample: `artifacts/tp2/serve_cache16a` (digest=0, SERVE_DUMP=0, nosync=1, idx_refresh=0) step 1 9,702/9,687 ms, `CHAIN_OK` both ranks, BDSTAT budget=0, BF16_USED 13/16 GB. Best measured serving step in the set; the 12 GB samples were 10.1–15.0 s.
- `serve_ffnsync` repeats the 12 GB serving setup with P6_FFNSYNC=1. Step 1 took 14,654/14,737 ms and added 45 syncs per rank. Attention and FFN totaled 14,203/14,013 ms. Rank 0 spent 4,383 ms in sync and rank 1 spent 510 ms. The wall time overlaps the prior range. Keep the extra sync disabled for serving.

### Dynamic routing projection harness (d2704aa kernel source)

- The old graph smoke used all-zero scales and checked one value. The harness now compares all 2,048 f64 output elements against the single-expert xhat, matvec, fixed-order reduce and yhat on each of two nonzero routes. It checks direct launches and replays of one graph, updates only the device route ID between replays, and requires the two outputs to differ. The experts share packed weights and differ in input scales.
- Both lefty and righty reported KB_PASS against the freshly compiled d2704aa candidate. ptxas validated sm_86 with zero compiler error matches. Stage kernel samples at grid 8192, block 256 were 0.336 ms / 12.50 GB/s on lefty and 0.542 ms / 7.74 GB/s on righty (logical packed bytes). These are synthetic samples, with no end-to-end speedup inferred.
- Reproduction: build exl3mv.vyb via the kernel compiler in native/build with module paths ../kernels and ~/Projects/Vyb/stdlib and write /tmp/exl3_route_current.ptx. On each Spark in /srv/models/vybforge, run: KB_CANDIDATE=/tmp/exl3_route_current.ptx ./vyb --module-path native/host --module-path ~/Projects/Vyb/stdlib /tmp/exl3_graph_route_check.vyb. The harness source is native/kernels/exl3_bandwidth_host.vyb, copied under that temporary name. KB_BASE and KB_TEST use the existing /tmp/vyb-kernel-bench/base.ptx and test.ptx fixtures.
- Next: gate one real layer with device routing, distinct expert weights, and rank ownership including zero local experts. Then run the 45x2 eager numerical gate and compare matched serving runs. fbdgate4 is the unchanged reference for this engine state and its two hashes are 9b68b010ba055641bc5af083c1086196.

### Distinct packed weights and graph replay A/B (d2704aa kernel source)

- Both Sparks passed the complete standalone harness with two separate resident trellises. The experts use identical scales, so different outputs prove that the replay followed the new device route into a different packed weight buffer. All 2,048 f64 outputs matched the corresponding single-expert reference bit for bit for both the direct and replay paths.
- Compare batches of 200 four-kernel projections, alternating direct and replay three times per Spark and synchronizing each batch. On lefty, direct batches took 34/35/35 ms and replay took 33/33/33 ms. On righty they took 36/35/35 ms and 34/35/35 ms. This is about 10 microseconds per call on lefty and no median change on righty. The route table and all buffers were resident before timing. The measured route uses a constant-byte synthetic trellis. No serving speedup is established.
- Use the prior reproduction command with the updated harness copied as /tmp/exl3_graph_route_ab.vyb. Logs are /tmp/exl3_graph_route_ab.log on each Spark. Prioritize removal of real host preparation around one layer, then repeat the A/B with checkpoint weights. Graph replay alone did not show a repeatable material win across both nodes.

### Checkpoint layer 3 projection and empty local route

- The optional KB_CHECKPOINT fixture loads layer 3 gate projections for experts 0 and 1, including their distinct EXL3 trellises and scales. It uses the checkpoint tile map and production Hadamard/inverse generators, with a deterministic synthetic activation. Both nodes passed bit checks against the single-expert reference for every f64 output on both routes. A replay with the inactive route ID 0xffffffff overwrote a poisoned output with 2,048 positive zero values on both nodes. The experimental xhat, matvec and fixed-order reduce skip inactive slots. This exercises the rank-local zero contribution, not NCCL or end-to-end engine routing.
- Interleaved medians in milliseconds per 200 projections, as logged in /tmp/exl3_graph_checkpoint_prod_ab.log on each node: lefty staged direct 130, staged graph 129, direct gather 308, current single-expert 123. Righty 96, 95, 318, 93. Staging is necessary for the device-routed variant, but even with graph replay the projection is about 30 and 10 microseconds slower than the active kernel on lefty and righty respectively. The engine integration must recover more than that from host preparation before the new path earns promotion.
- Build as above with candidate output /tmp/exl3_route_inactive.ptx (ptxas sm_86, zero error matches). From /srv/models/vybforge on each Spark: KB_CHECKPOINT=/srv/models/glm53-checkpoint KB_CANDIDATE=/tmp/exl3_route_inactive.ptx ./vyb --module-path native/host --module-path native/glm53 --module-path native/torchload --module-path native/json --module-path ~/Projects/Vyb/stdlib /tmp/exl3_graph_checkpoint.vyb. The temporary harness is a copy of native/kernels/exl3_bandwidth_host.vyb.
- Next intervention: integrate one layer in coordination with the engine owner, with resident graph arguments and activation buffers across gate, up, SwiGLU, down and ordered combine. Measure the combined host preparation and execution cost. The 45-layer fidelity/serving comparison remains pending until the engine actually invokes this path.

### Device activation across a full checkpoint expert FFN

- Layer 3 experts 0 and 1 use all three real packed projections. The Vyb device activation preserves the serving clamp and f64 operation order, then writes f32 for the down projection. Both Sparks matched the host activation path byte for byte for the 2,048 f32 activations and 4,096 f64 down outputs for each expert. An inactive route through the full sequence also matched a zero vector. Both comparison arms use the same dynamic projection kernels and a deterministic synthetic input.
- ABBA wall-time comparison, 50 complete FFNs per batch, one completion sync per FFN. Lefty host activation batches took 97/96/97/97 ms, device activation 96/96/95/95 ms. Righty host 75/73/74/76 ms, device 72/71/72/72 ms. Median savings were 30 us per expert on lefty and 50 us on righty. This isolates activation computation and its transfers. The runs omit engine-side routing, expert preparation, weighted accumulation and NCCL.
- Candidate PTX: /tmp/exl3_full_ffn.ptx, ptxas sm_86 validated with zero error matches. Use the prior checkpoint command with this candidate, /tmp/exl3_full_ffn.vyb as the harness copy, and the additional module path native/kernels. Both logs are /tmp/exl3_full_ffn.log and end in KB_PASS.
- Next: measure the actual engine host staging one layer at a time. The activation-only gain is too small to justify promoting the path. Keep the verified clamp and down projection operation order while moving expert selection, per-expert preparation and ordered accumulation onto the device.

### Ordered device accumulation for the rank-local expert output

- Added exl3_combine_ordered for one token. It consumes projected f64 rows and f64 weights in the active serving loop order, ascending expert ID. Inactive slots are skipped before reading their projected row or weight. PTX emits separate mul.rn.f64 and add.rn.f64 instructions. The existing production entry points retain their parameter layouts.
- On both Sparks, the combined result matched the host loop bit for bit on all 4,096 values with two real checkpoint expert outputs and a poisoned inactive slot between them. The synthetic 1e16, -1e16, 1 cancellation check returned exactly 1 at its order-sensitive coordinate. The all-inactive route returned exact zeros. Both complete harness runs ended in KB_PASS. This is a rank-local test with no NCCL call.
- Isolated ABBA timings in ms per 100 sums: lefty host 3/3/4/3 and device 1/0/1/0. Righty host 3/3/6/2 and device 1/0/0/1. Host arm includes transfer of resident rows to the CPU and the sum back to the GPU. Device arm leaves the output resident and includes a completion sync. The savings are tens of microseconds in this fixture. Millisecond timer resolution limits the device figure. No production serving speedup has been measured.
- Reproduction uses the previous FFN harness command with /tmp/exl3_ordered_ffn.ptx and /tmp/exl3_ordered_ffn.vyb. Both node logs are /tmp/exl3_ordered_ffn.log. The candidate passed ptxas sm_86 with zero compile error matches.
- Next: feed ascending rank-local selections directly from the router into a preallocated slot table and bind its sum to the existing collective. The experimental FFN and combine now have component fidelity coverage. The full 45-layer eager comparison requires the engine to exercise them.

### One-layer connection to the production router and NCCL (gate in progress)

- P6_DEVFFN_LAYER=3 selects the device FFN for layer 3 at R=1, using the existing router choices, weights, and rank ownership. Slot IDs are in the old accumulation order. The device kernels read the fixed slab tables, keep the three projections, activation and ordered sum resident, and feed that sum directly to the existing NCCL all-reduce on stream 0. The old path remains available for missing slab data. This first integration uses direct launches and the existing host router.
- The full serving entry point compiled with zero error matches and the candidate kernel passed ptxas sm_86. The eager 45x2 pair job devffn3_gate1 was launched with the command below. Require DFFN_EXEC on both ranks for both decode steps in addition to the reference hashes before claiming validation.
- P6_DEVFFN_LAYER=3 P6_MOE_BATCH=0 P6_FPROJ_NOSYNC=1 P6_BF16_ATTN=1 P6_BFCACHE_GB=16 VRAM_GB=82 VRAM_OD=0 VYBFORGE_VRAM_OD=0 DROP_READ_CACHE=1 VYB_DROP_READ_CACHE=1 GX_DIR=/srv/models/glm53-checkpoint IDX_REFRESH=0 DIGEST=1 SERVE_DUMP=0 bash scripts/tp_pair.sh pair 45 2 devffn3_gate1
