# TensorFold, read from source — the architecture we are porting

Source: `ashhart/TensorFold` @ `/home/rick/glm53-tensorfold-spark/vendor/TensorFold` (lefty), read 2026-11-25.
Family: `src/tensorfold/families/glm5_next/` — GLM-5.3-Flash, CUDA engine. Our checkpoint is the EXL3 one
(`Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw`), which TF serves as an experiment; its recipe numbers are the target.

## 1. The measured facts that bound everything

From `docs/recipes/glm-5.3-flash.md` (their own numbers, two DGX Sparks, one stream, 64-token replies):

| Config | Code sampled | Chat sampled | Code greedy | Chat greedy |
|---|---|---|---|---|
| vLLM MTP=3, EXL3 | 24.5 | 24.3 | 32.2 | 24.7 |
| **TensorFold, EXL3** | **36.4** | **29.7** | **43.8** | **32.9** |
| TensorFold, MLX 4-bit | 49.4 | 43.3 | 66.3 | 45.2 |

43.8 tok/s = **22.8 ms/token** on the same EXL3 weights we load. That is the bar, on our checkpoint, measured.

**Where the time goes** (their one-row step, MLX weights, `docs/recipes/glm-5.3-flash.md` "Where the time goes"):
one-row step **29.6 ms** = experts 13.4 ms (at read rate) + dense 4-bit matmuls 9.7 + 90 all-gathers 2.4 +
hyper-connections and KDA chains 2.2. On **EXL3** the same 1-row window costs **57 ms** (91 ms at 8 rows),
because every non-expert weight is BF16, so a token reads **10.7 GB/Spark against 5.0** on MLX.

**The physics check:** 10.7 GB at 208–220 GB/s = ~50 ms. Their step is 57 ms. **They are at the memory's read
rate.** Their expert kernel alone reads at "208 to 220 GB/s at 1 to 8 rows" where ExLlamaV3's own manages
127–158 GB/s on the same part.

**Ours:** 4.2 GB/token read at ~208 MB/s → 16–24 s/token. Same silicon. **The 1000x is entirely access pattern
and per-token work, exactly as the standing goal says — and TF's source says how.**

## 2. The six mechanisms, with sources

### (a) 4-bit weights go to tensor cores; they are never materialised (`cuda/qmm.py`)

```
For weight group g (64 inputs, one scale s, one bias b per output column):
  P[m,n,g] = x[m, g-block] . q[n, g-block]     tensor cores: bf16 x integer-valued bf16 -> fp32
  y[m,n]   = sum_g  s[n,g]*P[m,n,g] + b[n,g]*xs[m,g]
```

`xs[m,g]` is the fp32 sum of the group's 64 inputs, so the **bias term is a rank-1 correction**, not a
per-element dequantise. K groups are split into `SK` slices **fixed by the weight's shape, never by the row
count**; slices are summed in order. "A row's bits never depend on the row tile or on the other rows."

Words are **regrouped once at load** into `[N/64][K/64][64][8]`, so "a program's group is one contiguous 2 KB
block" — streaming, coalesced, and the scales/biases are group-major `[K/64][N]`.

Per-shape tuned settings (`SHAPE_SK`, `SHAPE_CFG`) took dense matmuls 11.05 → 9.73 ms per 1-row forward.
That is a 1.3 ms tax on the whole step; the structural win is the arithmetic, the tuning is the last 12%.

### (b) The EXL3 tile layout *is* the mma fragment layout (`cuda/exl3.cu`)

The header comment, verbatim: "a 16x16 tile is 32 little-endian 32-bit words; lane L of a warp decodes the
tile's values 8L..8L+7 from words L-1 and L, and those eight values are **exactly the B fragments of two
mma.m16n8k16** (columns 0–7 and 8–15 of the tile), so a tile goes from memory to the tensor cores **without a
shuffle or a layout change**."

That is the whole reason 208–220 GB/s is reachable: memory → registers → `mma.sync` with zero reformat, and the
codebook is two instructions (`mcg2`: a multiply, a mask/xor, `__byte_perm`, `__hadd2`). The Hadamard rotations
run "as warp butterflies in fp32" around it (`HAD_SCALE = 1/sqrt(128)`).

Exactness rule they hold: "Every output depends only on its own row … warps and splits are summed in a fixed
order (shared memory, then the epilogue kernels), **never with atomics**."

### (c) Grouped expert kernels — one program per (distinct expert, column tile, member tile) (`qmm.py`)

`moe_gateup` / `moe_down` "run the same arithmetic over the window's distinct experts: one program per
(distinct expert, column tile, member tile) gathers the rows that picked the expert, so **an expert's weights
are read once per window however many rows share it**, and every (row, expert) pair gets the same bits."
GLM's limited SwiGLU is folded into the gate/up epilogue: `bf16(bf16(silu(min(g, L))) * clip(u, -L, L))`.

Measured: "a verify row costs only the experts it adds, 6 to 10 ms". And "Expert kernels at 2 groups a step and
2 stages (same bits): a MoE layer 12% faster at 1 row, 18% at 4 rows".

### (d) KDA is ONE kernel per layer per window (`cuda/kda.cu`, `kda.py`)

"KDA as one kernel per layer and window (one block a head runs the chain of rows), and one launch that replays
every layer's kept prefix at commit" — exact KDA windows, **no per-row launches**. `kda_block` is then:
`matmul(proj)` → 2 small matmuls (`fb`, `gb`) → `kda.chain` → `out_proj`. Five kernels for a whole layer.

### (e) CUDA graphs per (window rows, KDA parity), collectives included (`cuda/graphs.py`)

45 lines. One graph per `(R, parity)` for the model, one per row count for the MTP head; NCCL all-gathers are
**captured inside the graph** ("an all-gather captured in a CUDA graph takes about 28 us against 17 us eager",
which they accepted). Effect: serial step 29.6 ms with **zero host round trips per token**.

Contrast with us: 7,362 launches + 38,256 param writes per token, not captured.

### (f) Drafting is part of the design, not an extra

Serial EXL3 is ~57 ms/step = **17.5 tok/s**. The 43.8 comes from committing ~2.5 tokens per 57 ms window:
MTP head drafts (up to 3, probability product ≥ 0.35) or DFlash2 (up to 5), chosen **per request** by measured
committed-tokens-per-ms, with both drafters' caches kept current. "About half of an MTP draft step is the
154,880-row head."

So: **45 tok/s on EXL3 = a ~57 ms step × ~2.5 tokens/window.** Both halves are required.

## 3. What our engine does instead (measured this session)

| | TensorFold | VybForge today |
|---|---|---|
| weight read per token | 10.7 GB (EXL3) from **resident** memory | 4.2 GB from **disk per token** |
| effective read rate | 208–220 GB/s | 208 MB/s |
| per-tensor operations | one program per expert, 2 KB contiguous | ~2,100 `gx_read`s of 4 KB, 0.93 ms each |
| 4-bit weights | integer bf16 → mma, scale/bias in epilogue | **dequantised to f64**, then GEMM |
| kernels per step | ~225 (~5/layer) | 7,362 launches + 38,256 param writes |
| host per token | 0 (graph replay) | 45,618 round trips |
| kernel dispatch | CUDA graphs incl. NCCL | none |
| window | 1–8 rows, bit-identical at any width | 1 row |
| drafting | MTP + DFlash2, per-request choice | MTP present, slow path |

The two structural killers, in order of size:
1. **`deq_bf16` materialises f64 weights.** TF never forms a weight matrix at all. `stageS` 4.2–7 s/token.
2. **Per-tensor disk reads with per-call overhead.** TF reads once at load into memory and never touches disk
   during decode. Our 2,100 reads/token × 0.93 ms = ~2 s, plus the deq that follows each.

## 4. The port, ordered by measured value

**P0 — load the weights resident, once.** All experts (152.2 GB total, 76.1 GB/rank) live in unified memory;
decode touches no disk. Blocked today only by prefill workspace colliding with the slab (STEP 28): fill the
slab **after** prefill. Removes ~2 s/token of reads and makes the rest measurable.

**P1 — kill the f64 dequantise: the row-invariant 4-bit matmul.** Replace `deq_bf16` + GEMM with TF's
arithmetic: integer bf16 weights × bf16 activations → fp32 tensor-core products, scale and bias in the
epilogue, K slices fixed by shape and summed in order. Words regrouped once at load. This is the single
largest item (`deq` 350–474 ms/layer in prefill; the whole `stageS` window).

**P2 — the EXL3 grouped GEMV for routed experts.** One kernel per (distinct expert, column tile, member tile);
decode the trellis straight into mma B fragments; Hadamard as warp butterflies; warps and splits summed in
fixed order, never atomics. Target: experts at ~200 GB/s.

**P3 — KDA as one kernel per layer.** We currently do a host sequential recurrence (measured cheap at 1.5 ms,
but it forces per-row launches and blocks graph capture).

**P4 — CUDA graphs per (rows, parity), collectives captured.** Removes all 45,618 round trips. Only worth doing
after P1–P3, because a graph captures whatever the step is; capturing a 20 s step captures 20 s.

**P5 — drafting (MTP, then DFlash2 policy) to convert a ~57 ms step into ~23 ms/token.**

## 5. The honest arithmetic of the target

```
TF EXL3, serial:      57 ms/step                      = 17.5 tok/s
TF EXL3, drafted:     57 ms/step x ~2.5 tokens/window = 22.8 ms/token = 43.8 tok/s
Ours today:       20,000 ms/step                      = 0.05 tok/s
```

The 22.2 ms/token bar is reachable **only** as (P1+P2 → ~57 ms step) × (P5 → ~2.5 tokens/window). There is no
single change that delivers it, and no amount of measurement infrastructure substitutes for P1 and P2.

## 6. What TF tells us NOT to do (their "Tried and rejected")

- Dropping the page cache after loading: "it set off about 25 GB of page migration during the benchmark" and
  made runs slower. Our `fadv_janitor.py` is exactly that; TF measured it as harmful.
- NCCL channel/rail tuning: none beat the defaults.
- Fine-grained per-shape launch tuning before the structure is right: within noise at their scale.
- Draft-head tricks (smaller vocab head, cooler sampling): no gain or worse.
- Page migration (4 KB) is their dominant slow-run cause on GB10 — 19/120 runs. Relevant to our variance.

## 7. The finding that changes P1 on OUR checkpoint

`cuda/weights.py`: "With an EXL3 checkpoint the routed experts are `exl3_mm.Exl3Experts` and the shared expert a
BF16 MLP of its own; **every projection above is a `qmm.B16` instead of a `qmm.Q4`**, the embedding a BF16 table."

So on the EXL3 checkpoint we load — the one we have been running — the non-expert weights are **already BF16**.
Our decode path calls `deq_bf16` on them, which materialises **f64**: it doubles the bytes and does a
dequantise that has nothing to dequantise.

This makes P1 cheap in its first half and it is the change to make first:

    P1a  non-expert projections: resident BF16 (they already are) + mm_bf16, NO deq at all
         We already have mm_bf16 and bf16_dev (Stage A/B). The gap is selection and residency, not kernels.
    P1b  routed experts: the EXL3 grouped GEMV (P2) -- this is the only place a 4-bit decode belongs.

It also explains a number we never reconciled: the deq cost did not fall when the slab was full, because the
bytes were never the issue -- the f64 widening and the per-call overhead were.

And a second confirmation from the source, load-once: every file access in the family is in `split.py`
(load-time `np.memmap`) or the drafter loader. `forward.py`, `qmm.py`, `kda.py`, `attention.py`, `glue.py`,
`sparse.py` contain **no disk I/O at all**. Decode never touches storage -- our `gx_read` per token is the
single largest structural difference between the two engines.

## 8. The counter-example in our own code, line by line

`native/glm53/glm_engine.vyb:349` `deq_bf16`, executed 276x per step (measured `SEC KSTAT deqs=276`):

    359  cuMemAlloc(q, raw.len())      staging allocation            every call
    362  cuMemAlloc(o, n * 8)          output is n x 8 BYTES = f64   <- TF never forms a weight matrix
    365  cuMemcpyHtoD(q, raw)          upload packed bytes           TF loaded these at startup
    370  cuda_launch4i(dequant...)      one kernel launch            TF decodes into mma B fragments
    375  cuCtxSynchronize()            FULL DEVICE SYNC, per call    TF: one graph replay per step
    377  cuMemFree(q)                  free staging (o left to caller)

So a token costs 276 allocations + 276 uploads + 276 launches + **276 device-wide synchronises**, each
returning an f64 matrix that TF would never build. That is the 1000x, named:

    TF      weights on device; one mma reads a 2 KB tile straight from memory; 1 sync per STEP
    Ours    per tensor: alloc, upload, launch, full sync, f64 output; 276 syncs per TOKEN

The sync is the worst part and it is not a size problem: a device-wide synchronise between every one of 276
tiny operations destroys pipelining entirely, which is why the step cost never tracked bytes or slab coverage.

P1a rewritten, exactly: replace `deq_bf16` at the non-expert sites with (i) a one-time `bf16_dev` upload at
load and (ii) `mm_bf16` on that resident device buffer -- 50 call sites, the machinery (`mm_bf16`,
`mm_bf16_d`, `bf16_dev`, `bf16_map_dev`) already exists and is gated. No dequantise, no per-call alloc, no
per-call sync.
