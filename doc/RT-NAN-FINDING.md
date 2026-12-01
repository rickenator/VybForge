# P6_MOE_BATCH=1 poisons the residual stream at layer 7 — corrected root cause

Rewritten 2026-11-29 after the evidence below superseded the first version of this file (which blamed the
router). Keep both the symptom chain and the exonerations: three earlier hypotheses were disproved by
measurement, and a future session should not spend runs re-deriving them.

Config for every measurement: pair (lefty rank0, righty rank1), NLAY=45, VRAM_GB=82, P6_BF16_ATTN=1,
P6_BFCACHE_GB=16, DIGEST=0, SERVE_DUMP=0, GX_DIR=/srv/models/glm53-checkpoint. Artifacts named per run.

## The fault

    artifacts/tp2/brt6  (P6_MOE_BATCH=1, probe MOEB_ACCNAN inside moe_batched):
    MOEB_ACCNAN ekey=18144 E=6 n=4096/4096 yv0=nan
    RT_SEL lkey=3..7   h20=-0.02 .. -0.27   c2nan=0/4096      (clean)
    RT_SEL lkey=8..    h20=nan              c2nan=4096/4096   (dead)

ekey 18144 = 7 * 2592 = layer 7. `yv` is the down-projection output of `fused_proj_all` for the batched
group; it comes back all-NaN, the weighted-combine loop writes that into `accr`, and the accumulator that
`moe_batched` hands back is all-NaN. That NaN enters the residual stream, so layer 8's `collapsed2` is NaN,
so layer 8's `h2` is NaN, so `sigmoid(logits)` is NaN, so every top-k comparison `NaN > -1e30` is false and
`rsel` keeps its -1 initialiser.

## The symptom chain (what it looks like if you start at the wrong end)

1. `rsel` all -1 from layer 8 -> `SEC moekern experts=0 res=0 read=0` on layers 8-44.
2. The batched path refuses with `MOEB_E0 ... first=-1,-1,-1,-1` on layers 8-44 (E==0 after the parity filter).
3. `CHAIN_OK` still prints. It is rank-to-rank agreement; both ranks are poisoned identically. A
   `tp_pair.sh gate` against the single reference would NOT catch it either, because the reference runs the
   same engine and the same `P6_MOE_BATCH` setting.
4. Step time is meaningless on these runs (53.5 s vs the 9.0 s baseline): the model is not computing 37 of
   its 45 MoE layers.

## Disproved hypotheses (do not re-run these)

* "The router is broken." No: `sel/sco/log/blen` = 8/288/288/288 and `bias[0]` is healthy throughout. The
  router is correct and is being FED NaN.
* "It is a layer-index threshold." No: at NLAY=10 (artifacts/tp2/brt1) layers 3-9 are clean, lkey=8 and 9
  included. It depends on the batched path, not on the layer number.
* "It pre-dates today's MoE work / is unrelated to P6_MOE_BATCH." No: artifacts/tp2/brt5 ran the SAME
  45-layer config with `P6_MOE_BATCH=0` — layers 3-11 clean (`c2nan=0/4096`, h2 finite, CHAIN_OK).

## What is already fixed and verified (keep these)

* `_e` kernels: `mvnodB_det_e` / `exl3xhat_e` / `mvnodR_e` / `exl3yhat_e` exist in exl3mv.vyb but were in no
  built PTX (the PTX dated 2026-11-23), and the engine loaded the single-expert names for the batched call.
  Both fixed: PTX rebuilt (native/build/exl3mv.ptx, 24 entries, ptxas-validated sm_86), a separate `_e`
  handle set added so the per-expert fallback keeps its single-expert kernels, and tp_pair.sh now stages
  `native/build/*.ptx` (it staged no PTX at all before). This is what took the path from rc=700 on every run
  to running at all.
* `ekey` (not `lkey`) passed to moe_batched — the slab index must use the global per-layer key.
* `nxf = E*B*nin*8` — the host activations are f64 and were copied into a buffer sized for f32 (rc=1
  INVALID_VALUE).
* Uniformity guard on the nine slab lengths; per-stage syncs behind `P6_FPALL_CHK=1` (off by default: five
  syncs per projection cost ~6x step time, syncs 194 -> 996).

## Tooling note

`vv != vv` does NOT detect NaN in this runtime: a probe counting NaNs that way reported `h2nan=0/4096` while
`h2.get(0)` printed `nan` on the same line. The reliable test is a NaN failing BOTH comparisons:

    bad<Int> = 1
    if (v < 0.0) { bad = 0 }
    if (v >= 0.0) { bad = 0 }
    # bad == 1  <=>  NaN

## The fault is intermittent, not deterministic (2026-11-30)

Same env, same 45 layers, same knobs — different outcome:

| run | layers | moebatch | MOEB_ACCNAN | h2/routing NaN |
|---|---|---|---|---|
| brt6, brt7, brt8 | 45 | 1 | 1 each | 9 RT_SEL rows |
| brt45 | 45 | 1 | 0 | 0 |
| brt9 | 10 | 1 | 0 | 0 |
| moebnan1 | 8 | 1 | 0 | 0 |
| bnan_a (probes live) | 45 | 1 | 0 | 0 |

`bnan_a` is the first run with the newer probes in the tree (MOEB_E0 / MOEB_SKIP / MOEB_PROBE1 counting
NaN in gv, uv, act and the stacked sub block; MOEB_ACCNAN on the returned accumulator). Nothing fired, the
run was `CHAIN_OK`, and step times were 60,310 ms (t0) and 9,518 ms (t1). So a single clean run does NOT
disprove the fault, and a NaN that only appears in some runs points at a read of memory that is sometimes
invalid (wrong length, freed block, stale pointer) rather than at deterministic arithmetic.

What the next reproducer must capture is `MOEB_PROBE1`, because it splits the pipeline in one line: `act`
clean with `accr` NaN puts the fault inside the down `fused_proj_all` (stage 3 decode / stage 4 reduce /
stage 5 yhat or its `sv` table); `act` already NaN puts it in the gate/up calls or the swiglu. Run the same
config repeatedly until it fires — the probes are one-shot-capped, so a clean run leaves no trace.

One new observation from `bnan_a`, and it is NOT a fault: `MOEB_E0 ekey=101088 lo=0 hi=288 stp=2
first=277,51,183,27` (rank 0, layer 39, step 0). With `stp=2` under WORLD=2 rank 0 owns the EVEN expert
ids, and this layer's whole top-8 was odd, so the rank legitimately has nothing to compute. The batched
path declines and the per-expert path + collective handle it. Keep the print — it is a gauge for how often
a rank owns an empty group, and it must not be read as a failure.

## Thirteen 45-layer attempts since, none reproduced it (2026-11-30 12:47-16:40)

`scripts/bnan_repeat.sh 4 45 2` ran four more 45-layer moebatch=1 legs with the probes armed
(`bnan_r1_125900` .. `bnan_r4_131620`), then two `scripts/ab_moebatch.sh` runs contributed eight more
B legs (`abmb_B_1..3` at REPS=3, `abmb_B_1..5` at REPS=5). No `MOEB_ACCNAN`, no `MOEB_PROBE1` in any of
them, `CHAIN_OK` every time. With `bnan_a` that is thirteen clean attempts at the config brt6 failed in.
Step-1 times across those legs span 8,420 to 12,562 ms.

Every B leg declines the same layer deterministically: `MOEB_E0 ekey=101088` (layer 39) plus a
`MOEB_REFUSE ekey=101088`. That is not the NaN and not random — layer 39 always has an all-odd top-8 under
`stp=2`, so rank 0 owns nothing there and the batched path hands the layer to the per-expert path.

Put the record in order before drawing a conclusion from that: brt45 (19:28) was CLEAN with the same knobs,
brt6/7/8 (20:14, 20:24, 20:35) each logged `MOEB_ACCNAN`, brt9 (20:42, 10 layers) was clean, and every run
since has been clean. The three failures sit inside a 21-minute window on 2026-11-29 — inside which no
commit to `glm_engine.vyb` landed (0d6e2f6 17:55, 104b0ac 18:40, 47f863e 18:55) — so a transient worktree
or PTX state that evening, or a genuinely rare condition, both remain open. Do NOT write this up as fixed:
the honest statement is "not reproduced in five attempts since the cluster", and the way to close it is a
larger batch (`bnan_repeat.sh 10 45 2`, ~5 min per leg) with the probes armed rather than another single
run.

Side note worth having: `bnan_r4` at 9,141 ms is the fastest 45-layer serving-mode step recorded so far,
with `P6_MOE_BATCH=1` engaged. It is NOT a batching speedup yet — the batched path declines on some layers
(`MOEB_E0`, `MOEB_SKIP`), the run is digest-off, and batched arithmetic has never been hash-gated. Price it
with a DIGEST=1 leg against `9b68b010…` before quoting it.

## Where to look next, cheapest first

1. Split `yv`'s pipeline: is `act` (the down projection's INPUT) already NaN, and what does the raw DtoH hold
   before the swiglu combine? If `act` is clean the fault is inside the down `fused_proj_all` (stage 3 decode,
   stage 4 reduce, stage 5 yhat and its `sv` table); if `act` is already NaN the fault is earlier — the
   gate/up calls and the swiglu between them.
2. Compare layer 6 (clean) against layer 7 (NaN) in the SAME run: print E and the nine slab
   pointers/lengths for both. E was 6 at layer 7. The uniformity guard proves the lengths are EQUAL across
   experts, not that they are the length the kernels' derived grid assumes.
3. Check `vd2` (`svTab`) for layer 7: a zero or bogus `sv` pointer makes `exl3yhat_e` read f16 garbage from
   address 0. The guard only tests `vram.get(vix+16) != 0`, not that it is a sane pointer.
4. Timing comparison only once the NaN is gone: `P6_MOE_BATCH=1` vs `0`, interleaved (A B A B), medians of
   >=3 legs, DIGEST=0, FPALL_CHK off.
