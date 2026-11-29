# Device-resident decode: what the other implementations do, and what we adopt

Written after the measurement in STEP 174: our decode step is 8,138 ms at 45 layers with the model fully resident,
fragmented across ~473 separately-timed regions (moestage 84, moexpert 164, attnC 34, p2dsa 44, qkvB 34, p2kda 34,
plus layerbody 45). No single region is large enough to win by optimising it. The bar is 22.2 ms/token.

## What llama.cpp does (the closest match to our hardware)

`llm_graph_context::build_moe_ffn` (src/llama-graph.cpp):

    router matmul  ->  softmax  ->  ggml_top_k  ->  THREE ggml_mul_mat_id (gate, up, down)
                                                  ->  activation  ->  weighted reduce

The decisive property is `ggml_mul_mat_id`: **one op, all experts**. It takes the weight tensor, a small tensor of
selected expert ids, and addresses each expert as `base + id * stride`. The CPU/GPU kernel loops over the selected
experts INSIDE the kernel. Since PR 6387 ("use the same tensor for all the experts") there is one weight tensor per
projection rather than one per expert, so the launch count does not scale with expert count.

Resulting launch shape per token: 3 MoE ops x layers, plus attention. Everything stays device-side; activation
quantisation is fused into the matmul.

Upstream llama.cpp still fights fragmentation on CPU (PR 11666 "chunking support to mul_mat_id", PR 20596 removing
barriers) -- i.e. even the reference implementation had to collapse per-expert work to get bandwidth out of it. Their
documented symptom is our symptom.

## What vLLM does

`vllm/model_executor/layers/fused_moe/`: `fused_moe` is ONE kernel per layer covering gate+up+activation+down, with
`fused_topk_router` and all indirection-table construction done on-device ("CUDA-graph compatible: all indirection
table construction happens on-device via Triton kernels"). `GroupedTopk` adds a batched CUTLASS FP8 path.

The property to copy: **no host round-trip inside the layer**, so the whole step can be captured as a CUDA graph.

## What CUTLASS does

Grouped GEMM: one kernel launch, per-expert problems described by offsets along M (`offsets_along="m"`), block-scaled
collectives for quantised weights. Same principle: the expert count is a loop inside the kernel, not a loop of launches.

## What we do today, and why it costs 8 s

`moe_tail_step` (native/glm53/glm_engine.vyb) walks experts in host code and, per expert, calls host-visible helpers:
`deq_cached` / `res_get_host` / `mm_bf16` / `mm_host`, each of which allocates device buffers, copies HtoD, launches,
copies DtoH and synchronises. The layer body manipulates `Vec<Float>` on the host (`hc_glue`, `rms_rows`, push loops),
so the GPU is idle between stages. Measured: `mm_host` alone is 107 calls, 340 ms -- small -- but the same pattern is
repeated across every stage, and the stages add up to 8.1 s.

The weights are already in the right place (a resident slab with a per-(layer, expert, tensor) base/nbytes table,
`tbl`). The math is in the wrong place.

## Target structure for us

Per layer, device-resident, 4 launches:

    1. attention (KDA or DSA as appropriate)          -- x, k/v cache, output, all device pointers
    2. router + top-k + softmax                        -- ids[n_e] and weights[n_e] written to DEVICE memory
    3. moe_id_gemv(gate, up) with the id table         -- base + id*stride, activation fused
    4. moe_id_gemv(down) + weighted combine            -- the same id table

No host vector may appear between (1) and (4). The step must become CUDA-graph capturable (that is what makes the
~3,953 syncs disappear), which is only possible once no stage needs the host to compute an address.

## Kernel interface (first milestone)

`native/kernels/moe_id.vyb`, one entry kernel:

    moe_id_gemv(p<Int>)
      p+0   x        device ptr, f32, [rows][K]
      p+8   ids      device ptr, i32, [n_e]        selected expert ids
      p+16  wbase    device ptr, i64, [n_experts]  per-expert weight base (from the slab's tbl)
      p+24  sbase    device ptr, i64, [n_experts]  per-expert su/sv base (same table)
      p+32  out      device ptr, f32, [rows][N]
      p+40  n_e, rows, K, N, stride, flags        (i64 words)

  The kernel loops over `ids[0..n_e]`, loads `wbase[id]`, and runs the existing 4-bit trellis decode + matvec in
  place (`exl3mv`'s arithmetic, unchanged, so the numerics are the ones already gated), writing into `out`.

First milestone: ONE layer, ONE launch for gate+up, chain-gated against `9b68b010` at 6 layers. A kernel that is not
gated is not done.

## Order of work

1. `moe_id.vyb` + driver wiring for one projection; gate at 6 layers.
2. Fuse gate+up+SiLU into it; gate.
3. Fuse down + combine; gate.
4. Move the router/top-k on device; gate.
5. Attention: same treatment (the KDA recurrence is the harder half; DSA first).
6. CUDA graph capture over the step; measure tok/s, bracketed.
7. Batching R=4-8 on top of the resident, graphed step.

## What must not change

- The chain gate (`9b68b010` 45x2, `e0b9f34d1246` 45x4) after every step. If a fused kernel changes numerics, that is a
  deliberate re-baseline with a quantified logit delta, recorded -- never a silent break.
- Interleaved A/B, medians, both ranks alive. The Sparks drift 12.6-20.1 s for identical config.

## What already exists in this repo (checked, not assumed)

- Kernel toolchain works: `vyb --kernel ../kernels/exl3mv.vyb --ptx /tmp/x.ptx` builds on the node (rc=0, 3,231
  lines of PTX). New kernels are Vyb source compiled to PTX, so "substrate is Vyb" is not violated by this route.
- `native/kernels/moe.vyb` (170 lines) already contains a 3-kernel MoE block — `moe_route`, `moe_act`, `moe_down` —
  matching the reference routing (sigmoid / noaux_tc, top-8, x2.5 scale). `native/host/moe_driver.vyb` loads it.
- BUT it is FIXTURE-shaped: weights are plain f32 (`ldf`) with ONE pointer per projection (`wg_e/wu_e/wd_e`), so every
  lane reads expert 0's weights. Its own header says the per-expert pointer table "arrives with the loader (P4)".

So the missing piece is exactly the thing llama.cpp and vLLM get right, and it is two concrete additions:

1. **Per-expert pointer tables** in the kernel param block — `wg_tab`, `wu_tab`, `wd_tab` (i64*, one entry per expert)
   indexed by the selected id, replacing the single `wg_e/wu_e/wd_e` pointers. This is `ggml_mul_mat_id`'s
   `base + id * stride`, except our table is already explicit (the slab's `tbl` gives base+nbytes per
   (layer, expert, tensor)), so no stride arithmetic is needed.
2. **Inline EXL3 trellis decode** in the expert matvec (the arithmetic `exl3mv.vyb` already has and that is chain-gated),
   because materialising f32 experts is impossible at 71 GB of 4-bit weights — it would be ~570 GB.

Neither is speculative: (1) is a param-block change plus an index in the per-lane weight pointer; (2) is a copy of
proven, gated arithmetic from `exl3mv.vyb`. The first gated milestone is one projection of one layer using the real
slab table, measured against `9b68b010` at 6 layers.
