# Native Vyb GLM-5.3 Flash on the Spark pair

## Release verifier

The Operation Home Run release target is 100 accepted output tokens/s
on each of code and math in a single interactive stream. The earlier
45 and 50 tokens/s thresholds are intermediate milestones.
Run the full 45-layer EXL3 model in Vyb on Lefty and Righty at TP=2.
Use CUDA and NCCL through Vyb FFI. TensorFold is the external comparison.

Both Sparks have `/srv/models/glm53-checkpoint`, with 83 safetensors shards.
The checkpoint metadata matched on both ranks on 2026-12-01.

| File | SHA-256 |
| --- | --- |
| config.json | `c752509dbad366815c9e4b3fe8687fd3582aa6f54458967bb6c77dfe05c839e4` |
| model.safetensors.index.json | `62db15566324e8849eb9bcfb9872e7f1ae788680264a8cb438626ea2b9b80a04` |
| tokenizer.json | `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d` |
| tokenizer_config.json | `98b1271574f41abf89427ae2dda030d94dc9478f0edc5a8bd240db213c6fd5fc` |
| chat_template.jinja | `41cff9af7b3a86c96751b107a8444f245fbda0bd5320b636a5bb1f7f4ba1a5c3` |
| generation_config.json | `230c30609ecbbb9e6583bedde8e7bdda0c6eb8fe5fad0eaeb3d1b293d751cb4f` |

Use the checkpoint chat template with a single user message and an assistant
generation prompt. Use the exact prompt text below and record the resulting
input IDs and lengths with the pinned tokenizer before performance tuning.
The Vyb verifier below pins 60 input tokens for code and 82 for math.
No context truncation or padding. Run greedy, single-stream decode and cap it
at 160 generated tokens. Run three independent serving trials per prompt.
Require at least 128 emitted tokens in each measured window. Discard the
first 16 emitted tokens from the throughput window, include draft,
verification, synchronization, and emission time, and measure TTFT from
request start. Report throughput, p50/p95 emission latency, and both ranks'
memory peaks for each run. A short response, crash, missing rank,
or unexplained memory growth is a failed trial.

### Code prompt

> Write a Python implementation of a persistent interval tree supporting insertion, deletion, and overlap queries. Include the full implementation, explanatory comments, and tests for overlapping endpoints, duplicate values, and immutable snapshots. Explain time and space complexity after the code.

### Math prompt

> Derive the generating function for the number of lattice paths from (0,0) to (n,n) that stay on or below the diagonal and have exactly k peaks. Give a combinatorial proof, extract the coefficient, verify the cases n=3 and n=4, and explain how summing over k recovers the Catalan numbers.

## Correctness

The legacy digest below predates the routed-prefill repair. Recapture the
eager and optimized references with routed experts enabled before release.

Replay the existing 45-layer, two-step TP=2 teacher-forced gate. The
arithmetic-preserving reference digest is
`9b68b010ba055641bc5af083c1086196` on both ranks. Require finite outputs
and the reference digest for arithmetic-preserving changes. For changes to
arithmetic, compare full per-layer outputs and final logits against the
frozen eager reference on the same inputs before timing. Require normalized
L2 error at most 0.001 at every checked boundary, with
`norm(candidate - reference) / max(norm(reference), 1e-12)`, and exact
greedy token-stream parity between the speculative and non-speculative
candidate over the full benchmark prompts. Reject nonfinite values.
Retain the gate artifacts and report any arithmetic change.

## Work log

### 2026-12-01

- Starting branch `codex/spark-tp2-device-ffn` at `9bd62ca`. Godzilla's
  main has six existing edits. Use the isolated Godzilla worktree at
  `/tmp/vybforge-spark-publish.0KcoOZ2g/worktree`.
- Existing evidence is under `artifacts/tp2/devffn_all_gate1` and
  `artifacts/tp2/devffn_all_perf1` in Godzilla's original checkout.
  The gate ran the device FFN 84 times on each rank and matched the
  reference digest. The serving attempt lost both ranks before timing.
  Righty's last recorded device memory use was 129,775,144,960 bytes.
  The logs do not establish what killed the ranks.
- Read-only checks showed both Sparks running TensorFold and about 11–12 GiB
  available per node. Godzilla's pair lock was free. No new rank was started.
  The existing pair launcher can kill any matching glm_serve process,
  so use an ownership-scoped launcher before running an unattended trial.
- The documented pair launcher targets a 20-token prefill with teacher-forced
  IDs and small KV buffers. Its result is a correctness or diagnostic
  measurement. The Vyb verifier must count tokens emitted to the client
  by actual autoregressive generation.
- Next experiment when the pair is available: run a controlled gate and
  warm baseline from the fixture-matched checkpoint, and log peak memory
  for slab fill, prefill, and decode independently on both ranks.
  Before then, prepare the owned-rank launcher and the autoregressive
  benchmark verifier from the isolated branch.

- The pair launcher now refuses to stage when a GLM rank is present, tracks
  its own rank PIDs, and verifies a per-launch marker before signaling.
  A local mock-SSH check started an owned dummy rank and preserved an
  unrelated dummy PID. Both scripts passed `bash -n`. The modified launcher
  has not run on the Spark pair yet.

- Godzilla built the Vyb serving entry point to an x86-64 object with the
  existing Vyb compiler. No GPU workload ran. Command from the worktree root:

  ```sh
  vyb="$HOME/Projects/Vyb"
  "$vyb/build/vyb" \
    --module-path native/glm53 --module-path native/tensor \
    --module-path native/json --module-path native/kernels \
    --module-path native/torchload --module-path "$vyb/stdlib/network" \
    --module-path "$vyb/bindings/cuda" native/host/glm_serve.vyb \
    --compile /tmp/vybforge-spark-7de2bb5-glm_serve.o
  ```

  The compiler verified the generated LLVM module. Build log on Godzilla
  at `/tmp/vybforge-spark-7de2bb5-compile.log`.
- Serving scope check: the current endpoint consumes teacher-forced IDs
  with a 40-row attention cache and sends one diagnostic draft token.
  Its prefill diagnostic uses the 288-expert constant as the logit width.
  The autoregressive path needs the full 154,880-token LM head, a
  context-sized cache, and a committed token stream. Keep the existing
  teacher-forced route available for numerical gating.
- The published branch's tokenizer still hardcodes the configurator's
  vocabulary. Bind the pinned GLM tokenizer and freeze the benchmark's
  rendered token sequences before performance changes. Existing
  `artifacts/glm53-tokenizer` on Godzilla has extracted vocabulary,
  merges, and added tokens that can be checked against the pinned
  tokenizer.

### GLM tokenizer and Vyb runtime fix

- Froze the input sequences in `native/tokenizer/verify_glm53_benchmark_prompt.vyb`.
  The pinned chat template produces 60 code tokens and 82 math tokens with
  one user message, no tools, and default reasoning effort. The code and math
  strings in the verifier are the prompts specified above. The extracted GLM
  tokenizer on Godzilla matches the checkpoint on all 154,820 vocabulary
  entries, 321,649 ordered merges, and 36 added tokens.
- The compiler traced a crash in both the new GLM and unchanged Qwen tokenizer
  to `read_all` handing a String with zero owners to an optional match that
  transfers an owned reference. The buffer was retired in the match arm and
  later freed while the caller was still parsing it. The Vyb fix is
  `0acff7f65a7c0c2279f137b5a3649a124979a0ca` on
  `rickenator/Vyb:codex/read-all-owned-string`. Its regression returns 7 with
  the old runtime and 0 with the fixed runtime.
- With that runtime, both Vyb benchmark inputs matched the frozen token IDs
  exactly and the existing Qwen pretokenizer passed all 22 cases. To rerun
  the GLM check, use the Vyb compiler built with the runtime fix:

  ```sh
  VYBFORGE_GLM_TOKENIZER_DIR=/path/to/extracted/glm53-tokenizer \
    /path/to/fixed/vyb --module-path native/tokenizer \
    native/tokenizer/verify_glm53_benchmark_prompt.vyb
  ```

- The Sparks are still serving TensorFold. Their installed Vyb binaries were
  left in place. The next native serving work is the full target-model
  logits path and an autoregressive request that supports the frozen inputs
  and emits the committed tokens as they become available.

### Native autoregressive serving and vocabulary head

- Checked the pinned checkpoint headers on Lefty. The untied LM head is
  BF16 [154880,4096] and the trunk norm is BF16 [4096]. The TensorFold
  reference reduces the four residual streams by their mean and applies
  the trunk RMSNorm before projection. The old Vyb teacher-forced
  diagnostic remains separately available with its historical output.
- Added native greedy generation to `/v1/generate?generate=greedy&ids=...&nsteps=160`.
  The route uses the input length for prefill, sizes DSA storage for the
  request, and feeds the selected token into the next decode step. Each
  rank loads its BF16 vocabulary shard in bounded chunks. Rank candidates
  are exchanged over NCCL and both ranks choose the same token, choosing
  the smallest ID on ties. Only rank 0 streams token ID events, followed
  by a completion event. The route currently requires 45 layers, one
  decode row, BF16 attention, and MTP disabled. Both frozen prompts fit
  its current upper limit of 256 prompt and 256 output tokens.
- Built the serving entry point on Godzilla with the Vyb runtime fix.
  `native/host/test_glm_target_head.vyb` passed on Godzilla in JIT mode,
  including negative logits, a winner on rank 1, tie-breaking, and a
  failed-rank marker. This checks host logic only. The CUDA head and
  NCCL selection still need the live 45-layer gate on the Sparks.
- The pair still has TensorFold resident. Do not replace its binaries or
  launch a VybForge model while the pair is unavailable. The next
  independent work is the Vyb streaming benchmark client and verifier.

### Caller-timed Vyb benchmark

- The shared frozen input fixture supplies the same token IDs to the Vyb
  tokenizer check and to `native/host/glm_bench.vyb`. Re-ran tokenizer
  verification with the fixed Vyb runtime and both contexts matched (60/82).
- The client sends the fixed 160-token greedy request, timestamps complete
  NDJSON token records with a local monotonic clock, and saves raw token IDs
  and receipt times. It requires the explicit completion event. The first
  16 emitted tokens are warmup, TTFT is measured from before request send,
  and throughput and nearest-rank p50/p95 use the following intervals.
- The report requires `code-1.json` through `code-3.json` and
  `math-1.json` through `math-3.json` in one directory. It rejects incomplete,
  malformed, short, or duplicate traces. Its ≥45 check applies separately
  to each workload's median. This is the throughput portion of the gate.
  Numerical parity, speculative/greedy equality, and per-rank memory
  evidence still need live model runs.
- Built the standalone client on Godzilla and tested it over loopback with
  split HTTP/NDJSON, 160 valid tokens, incomplete and short streams,
  invalid token framing, and trailing tokens after completion. The
  arithmetic checks reproduced 50 tokens/s medians and rejected an
  under-target median, a missing trial, and a copied trial. Mocked shell
  checks confirmed the pair launcher refuses occupied hosts, stores the
  client's trace and output, and propagates its failure.

Reproduce the client build from the VybForge worktree root with the pinned
Vyb runtime fix. To time from Lefty's loopback, use a build for Lefty's
architecture and set `BENCH_CLIENT` to its absolute path on Lefty.

```sh
"$VYB" --module-path native/tokenizer --module-path native/json \
  native/host/glm_bench.vyb --build /tmp/vybforge-glm-bench
BENCH_WORKLOAD=code BENCH_CLIENT=/path/on/lefty/glm_bench \
  GX_DIR=/srv/models/glm53-checkpoint   P6_BF16_ATTN=1 P6_BFCACHE_GB=16 SKIP_MTP=1 VRAM_GB=82 \
  bash scripts/tp_pair.sh pair 45 160 unique-code-trial-1
VYBFORGE_BENCH_REPORT_DIR=/path/to/six/traces /tmp/vybforge-glm-bench
```

The launcher writes `bench.json`, `client.log`, and both raw rank logs
under the run's artifact directory. Keep the original directories and
copy each `bench.json` under its corresponding name for the report. The
clean-build and GPU staging procedure for the final signed-off run is
still pending. TensorFold remains resident on the pair. No model or CUDA
benchmark ran there in this step.

### Coalesced device projection and shard reduction

- Added an opt-in `P6_GPU_TARGET_HEAD=1` path. The Vyb kernel maps one warp to
  one BF16 vocabulary row, so lanes read consecutive weights. A second
  kernel reduces the local maxima and leaves a 16-byte token/score pair
  ready for NCCL. The default path uploads a normalized row and reads back
  every tile of logits for host argmax. The new path keeps projection
  outputs and reduction on the device. It still computes stream mean and
  RMSNorm on the host. The arithmetic-preserving default is unchanged.
- Lefty's and Righty's CUDA 13 assemblers both accepted the generated PTX
  for the GPUs' reported SM 12.1. The projection uses 40 registers and
  4,096 bytes of shared memory with zero spills on that target. The serving
  entry point and CUDA test harness compiled on Godzilla, and the existing
  native host-selection test passed in JIT. No CUDA kernel was executed on
  the occupied pair.
- The CUDA harness checks all logits for an odd-width, partial final block,
  cross-block ties and nonfinite rejection. Once capacity is available,
  require this and the 45-layer numerical comparison before using device
  timings as evidence. The host and device paths sum in different orders,
  so use the frozen error and token gates rather than requiring identical
  floating-point bits for this change.

```sh
make -f native/Makefile VYB="$VYB" "$PWD/native/build/lm_head.ptx"
"$VYB" --module-path native/tensor --module-path "$VYB_CUDA_BINDINGS" \
  native/host/test_glm_head_gpu.vyb
P6_GPU_TARGET_HEAD=1 BENCH_WORKLOAD=code BENCH_CLIENT=/path/on/lefty/glm_bench \
  GX_DIR=/srv/models/glm53-checkpoint \
  P6_BF16_ATTN=1 P6_BFCACHE_GB=16 SKIP_MTP=1 VRAM_GB=82 \
  bash scripts/tp_pair.sh pair 45 160 unique-code-device-trial-1
```

### Device-resident KDA decode state

- Added opt-in `P6_GPU_KDA=1` for one-row decode. Prefill still computes
  the initial host state. The decode handoff uploads that state once and
  releases the host vector. Each KDA layer updates its resident GPU slot
  in place, with adjacent threads handling adjacent value columns. The
  kernel preserves the scalar reduction order and takes the existing host
  exponential of the vector log decay. Per-layer Q/K/V, decay, and beta
  still cross to the device, and the result crosses back for the host
  gated norm and projection. The 272 MiB of carried state stays on device.
- Compiled the serving path and native CUDA test driver. Lefty's and
  Righty's CUDA 13 assemblers accepted the kernel for SM 12.1 with no
  register spills and no barriers. PTX contains separate binary64 multiply
  and add instructions. The driver checks every output and updated state
  entry against a scalar Vyb oracle over two consecutive steps.
- TensorFold still occupies both Sparks. The GPU test driver and the
  45-layer numerical and throughput comparisons still need execution
  on available hardware.

```sh
make -f native/Makefile VYB="$VYB" "$PWD/native/build/kda_decode.ptx"
"$VYB" --module-path native/tensor --module-path "$VYB_CUDA_BINDINGS" \
  native/host/test_kda_decode_gpu.vyb
P6_GPU_KDA=1 BENCH_WORKLOAD=code BENCH_CLIENT=/path/on/lefty/glm_bench \
  GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
  SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 160 unique-code-kda-trial-1
```

- Vyb's parser rejected a normal `borrow(...)` at the beginning of a
  continuation line in the new call. The ownership lookahead started
  from raw input position rather than the actual identifier after
  whitespace. Fixed in `rickenator/Vyb:codex/multiline-borrow` at
  `e11115d8`. The two-keyword regression failed on the prior compiler
  and passed on the fixed compiler. The ownership and parser suites
  passed 74/74 and 50/50, respectively. The previous runtime read
  ownership regression still passes with both fixes.

### Absorbed MLA over the latent cache

- Added opt-in `P6_GPU_DSA_MLA=1` to the single-row DSA decode path.
  It applies the existing UK projection to the query, scores the
  selected cache rows in latent space, and applies UV after the
  weighted reduction. It never constructs the expanded K and V
  tensors. At 242 cache rows, those two old tensors account for
  60.5 MiB per DSA layer. The original index mask and expanded
  path remain available for comparison. The feature currently
  supports contexts up to 512 rows, including both frozen prompts
  and their 160-token runs. Cache upload and the final output
  projection still cross the host/device boundary.
- The native CUDA test compares with independently expanded K/V
  using different query, latent and value dimensions, checks a
  sparse mask, and requires an all-masked result of zero. The
  test driver and server compiled in Vyb. Both Sparks assembled
  the generated PTX for SM 12.1 without spills. The CUDA test
  and the 45-layer numerical and timing gates have not run,
  since both GPUs still serve TensorFold.

```sh
make -f native/Makefile VYB="$VYB" "$PWD/native/build/dsa_mla.ptx"
"$VYB" --module-path native/tensor --module-path native/kernels \
  --module-path "$VYB_CUDA_BINDINGS" native/host/test_dsa_mla_gpu.vyb
P6_GPU_DSA_MLA=1 BENCH_WORKLOAD=code BENCH_CLIENT=/path/on/lefty/glm_bench \
  GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
  SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 160 unique-code-mla-trial-1
```

### Lossless 45-layer numerical gate

- The existing text digests are useful for smoke tests, but quantize or
  saturate values. The old `P6_LOGITS` diagnostic also uses the
  expert-axis width. The new Vyb verifier compares the actual f64
  residual streams after each of 45 layers and the true rank-local
  77,440-token vocabulary logits after prefill and each decode step.
- The fixture is `tp2-prefill20-decode2`, with IDs
  `785,1234,4321,111,222,333,444,555,666,777,888,999,1010,1111,1212,1313,1414,1515,1616,1717,1818,1919`.
  The first 20 IDs are prefill and the final two are teacher-forced.
  Require both ranks, all 138 tensors per rank, finite f64 values, and
  per-tensor L2 error divided by `max(L2(reference), 1e-12)` of at most
  `0.001`. The verifier reports squared ratios. Capturing incurs I/O and
  is only for the numerical gate.
- The gate exposed a compiler bug. LLVM ordered inequality made Vyb
  `Float !=` return false with NaN operands, and the gate accepted an
  injected NaN. Use Vyb commit `49c77d34` or later from
  `rickenator/Vyb:codex/multiline-borrow`. The focused Float and Float32
  regression failed on `e11115d8` and passed after the fix in JIT and AOT.
- Godzilla compiled the Vyb server and verifier. A Vyb write/read round
  trip preserved three f64 values and the fixture check rejected a
  changed ID. Full-size synthetic traces passed for exact values and
  error within tolerance. They failed as expected for out-of-tolerance
  values, NaN, either infinity, extra data, truncation, and wrong rank.
  Both Sparks continue to serve TensorFold. The model comparison and
  timing remain pending.
- Next experiment when the pair is idle: capture the existing TP=2
  reference path, then repeat with each optimized decode path enabled
  independently. Retain both raw rank logs and captures.

```sh
# VYB, VYB_STDLIB and rank launchers must reference the fixed compiler build.
"$VYB" --module-path native/glm53 native/host/glm_numerical_gate.vyb --build /tmp/vybforge-glm-gate
GATE_FULL=1 GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
  SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 gate-ref-01
GATE_FULL=1 GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
  SKIP_MTP=1 VRAM_GB=82 P6_GPU_TARGET_HEAD=1 bash scripts/tp_pair.sh pair 45 2 gate-gpu-head-01
VYBFORGE_GATE_REFERENCE="$PWD/artifacts/tp2/gate-ref-01" \
  VYBFORGE_GATE_CANDIDATE="$PWD/artifacts/tp2/gate-gpu-head-01" /tmp/vybforge-glm-gate
```

### Transactional expert residency

- Eager residency recorded device pointers even when CUDA reported a
  failed copy. The on-demand path also ignored copy status and built nine
  temporary Strings per expert. Both paths now price the aligned group from
  metadata, read through one reusable scratch buffer, and publish all
  nine pointers only after every copy succeeds. A failed group leaves its
  entries and the committed-byte counter untouched, so the streaming
  fallback remains available. Eager fill skips unowned experts before
  their metadata lookup.
- A CPU fixture ran the Vyb upload transaction with injected short reads
  and copy failures on the ninth tensor. Neither failure exposed any
  pointer, an undersized budget performed no reads or copies, and a
  retry committed the expected aligned table entries and byte count.
- The rank wrapper previously overwrote the launcher checkpoint path
  with its default. It now preserves the explicit path and logs it in
  `TP_CHECKPOINT`, or exits before starting the engine if the index is
  unreadable. A mock rank received a path with spaces intact and rejected
  an unreadable index before launching.
- Both Sparks still serve TensorFold. These changes remove a source of
  silent wrong weights and on-demand host allocations. The original
  startup termination and its peak memory still need a live reproduction.

### Rank memory trace

- The pair launcher now enables Vyb memory samples on benchmark and full
  numerical gate runs. Use `MEM_TRACE=1` to enable them on a regular pair
  run as well. The server logs startup, CUDA context creation, the
  boundaries of expert residency, each eager-load layer, prefill, and
  decode completion. There are no samples between measured output tokens.
- `rank0.memory` and `rank1.memory` contain the samples alongside each run's
  raw rank logs. `rss_peak_kib` is the Linux process RSS high-water mark
  (`VmHWM`), and the final sample is required from each rank. CUDA's
  `cuda_used_bytes` is device-wide memory at the sampling point on that
  Spark. Use the maximum sample as a lower bound on the true device peak.
  Host RSS and CUDA memory are separate observations of a shared-memory
  device and must not be added together.
- Godzilla compiled the server with the trace. A native Vyb check read
  real process RSS and rejected missing, truncated, wrong-unit, and
  overflowing fields. A mock pair accepted two valid rank samples and
  rejected a missing rank sample and a failed rank-log copy, even when
  the output stamp was reused.
- Both Sparks still serve TensorFold. No model run or measured memory
  peak was collected. The next eligible full-model run should retain both
  rank logs even if startup terminates, so the last phase and slab layer
  can be compared against the prefill and decode snapshots from a
  successful run.

### Resident DSA cache and GPU index mask

- The opt-in `P6_GPU_DSA_MLA=1` path now transfers the three prefill DSA
  caches once and appends each new latent, index key, and gate row on the
  device. The Vyb index kernel pools keys, scores them against the current
  query, and writes the attention mask consumed by absorbed MLA. The
  supported context is at most 512 rows. The 2,048-row selection budget
  admits every four-row pool in that range, so the kernel retains
  score eligibility and the unconditional causal tail without sorting.
- At a capacity of 242 rows this eliminates rebuilding and uploading up
  to 968 KiB of latent history per DSA layer and decode step. A new latent
  row is 4 KiB. The indexer still uploads the new key and gate rows, query,
  weights, and APE. The serving path also skips the diagnostic host-cache
  snapshots when dumps and digests are disabled.
- Godzilla built the server, PTX, and the focused Vyb GPU test. The new
  index-mask cases cover alternating eligible and rejected pools, a full
  512-row context, and partial or all-tail contexts of 11, 3, and 1 rows.
  Both Sparks assembled the PTX for SM 12.1. The index kernel used 40
  registers, 8 KiB of shared memory, and zero spills on each.
- The GPUs remain occupied. The device test and full-model comparison
  remain pending. Once the pair is available, run the DSA test below,
  then compare `P6_GPU_DSA_MLA=1 GATE_FULL=1` against the established
  teacher-forced reference before timing the frozen workloads.

```sh
make -f native/Makefile VYB="$VYB" "$PWD/native/build/dsa_mla.ptx"
"$VYB" --module-path native/tensor --module-path native/kernels \
  --module-path "$VYB_CUDA_BINDINGS" native/host/test_dsa_mla_gpu.vyb
```

### Device KDA convolution and recurrence preparation

- The existing `P6_GPU_KDA=1` path now carries the three convolution
  histories on the device with the recurrence state. Prefill initializes
  them once. Each layer uploads its immutable convolution and decay
  preparation weights on its first decode step. Later steps upload only
  the current projected inputs and dispatch preparation and recurrence
  through the same stream.
- The preparation kernel advances causal convolution histories, applies
  SiLU and Q/K normalization, and prepares vector decay and beta.
  Q/K norm sums retain the reference channel order. The host reference
  path is still available. Projections and the output gate remain on
  the existing serving path.
- Godzilla compiled the server, PTX, and the expanded native Vyb GPU
  regression. It compares two successive prepared inputs and updated
  convolution histories with a scalar Vyb reference, in addition to
  the existing recurrence test. Both Sparks assembled the PTX for
  SM 12.1. Preparation used 64 registers, 4 KiB of shared memory, and
  zero spills on each.
- TensorFold is still resident on both Sparks. Next, run the GPU
  regression below and compare a full `P6_GPU_KDA=1 GATE_FULL=1` capture
  against the reference before timing. GPU arithmetic and throughput
  are still unverified.

```sh
make -f native/Makefile VYB="$VYB" "$PWD/native/build/kda_decode.ptx"
"$VYB" --module-path native/tensor --module-path native/kernels \
  --module-path "$VYB_CUDA_BINDINGS" native/host/test_kda_decode_gpu.vyb
```

### Resident FFN graph replay

- The device FFN had 2,592 synchronous pointer uploads and rewrote fixed
  parameter blocks on each layer change. The new path uploads the
  20,736-byte slot-major pointer table once when either the layer or
  committed slab size changes. It keeps the parameter blocks and their
  addresses stable for the same slab and projection handles.
- `P6_DFFN_GRAPH=1` captures the 15 fixed-shape routed FFN kernels on an
  explicit CUDA stream and replays the graph after updating routes,
  weights, and input. The executable is reused across layers and freed
  at request completion. Replay currently synchronizes its stream before
  the caller consumes the result. NCCL and other layers stay outside the
  capture. The pair launcher requires capture evidence on both ranks
  whenever this flag is enabled.
- A native Vyb CPU fixture verified one upload of all 2,592 pointers in
  the original order. A mock driver verified the Vyb-to-CUDA kernel
  parameter ABI, capture and replay call order, and failed-submission
  cleanup. Godzilla compiled the native server and the GPU fixture for
  two dependent GEMMs with updated parameter values on the second
  replay. A mock launcher rejected a missing graph on either rank.
- Lefty and Righty continue to serve TensorFold. The focused CUDA
  fixture, full 45-layer eager/graph numerical comparison, and graph
  timing remain pending.

```sh
make -f native/Makefile VYB="$VYB" "$PWD/native/build/gemm.ptx"
"$VYB" --module-path native/tensor --module-path "$VYB_CUDA_BINDINGS" \
  native/host/test_cuda_graph.vyb
GATE_FULL=1 P6_DEVFFN_LAYER=all P6_DFFN_GRAPH=1 GX_DIR=/srv/models/glm53-checkpoint \
  P6_BF16_ATTN=1 P6_BFCACHE_GB=16 SKIP_MTP=1 VRAM_GB=82 \
  bash scripts/tp_pair.sh pair 45 2 gate-ffn-graph-01
```

Compare the last run against an otherwise identical capture with
`P6_DFFN_GRAPH=0` using the native numerical gate.

### Draft checkpoint layout and input residency

- The mounted EXL3 headers show a BF16 pool bias of shape `[4,128]`,
  a BF16 pool gate projection of shape `[128,4096]`, and a BF16
  router of shape `[288,4096]`. The old stage treated the gate and
  router as short F32 vectors and the layer requested 384 router
  outputs. These are concrete buffer-size mismatches. The old
  startup failure has not been reproduced with the corrected loader.
- The native Vyb layout checks the actual shard dtype and byte length for
  all 25 staged tensors before the first MTP device allocation. It
  rejects short reads and releases staged weights if a later weight
  fails. The draft step now uses 288 router outputs and the real pool
  bias and gate. It reuses the resident input weights, including
  `eh_proj.weight`, instead of reading and dequantizing the 64 MiB
  BF16 projection on every draft row.
- The CPU-only preflight passed on the mounted checkpoint and rejected
  a header with a mistyped router. The index SHA-256 on the mount, Lefty,
  and Righty was
  `62db15566324e8849eb9bcfb9872e7f1ae788680264a8cb438626ea2b9b80a04`.
  The Vyb server compiled on Godzilla.
- Both Sparks still serve TensorFold. After the pair is free, run the
  MTP stage and two teacher-forced draft steps with `SKIP_MTP=0` and
  retain both raw logs. The draft path still needs live validation and
  integration with batched target verification.

```sh
"$VYB" --module-path native/glm53 --module-path native/json \
  --module-path native/torchload native/host/glm_mtp_preflight.vyb --build /tmp/vybforge-mtp-preflight
VYBFORGE_GX_DIR=/mnt/apex/rick/vybforge/glm53-checkpoint /tmp/vybforge-mtp-preflight
SKIP_MTP=0 MEM_TRACE=1 GX_DIR=/srv/models/glm53-checkpoint \
  P6_BF16_ATTN=1 P6_BFCACHE_GB=16 VRAM_GB=82 \
  bash scripts/tp_pair.sh pair 45 2 mtp-layout-01
```

### Batch target vocabulary projection

- The native GPU head now supports one through four hidden rows using
  a shared BF16 weight load in each warp. Each row retains the existing
  accumulation order and the score/token-ID tie-break. The CUDA
  parameter blocks for each batch width are initialized once.
- The target head packs the normalized rows into one upload and merges
  the rank-major result of one NCCL all-gather for the batch. The greedy
  GPU serving path uses the same implementation at width one. With
  `P6_GPU_TARGET_HEAD=1 GATE_FULL=1`, both ranks compare a four-row
  projection with four single-row projections over prefill outputs.
- The native CPU rank-selection test passed, including cross-rank ties
  and invalid candidates. A CPU fixture verified the normalized input
  layout and parameter-block choice for each supported width.
  Godzilla compiled the server and the GPU regression, which checks
  batch widths one through four, exact synthetic logits, and
  non-finite rejection. Both Sparks assembled the projection for SM
  12.1 with 46 registers and zero spills.
- Both Sparks remain occupied by TensorFold. The CUDA test and full
  model parity are still pending. The batched head is available to
  the speculative loop, whose draft-state commit and batched target
  layer execution still need integration and validation.

```sh
make -f native/Makefile VYB="$VYB" "$PWD/native/build/lm_head.ptx"
"$VYB" --module-path native/tensor --module-path "$VYB_CUDA_BINDINGS" \
  native/host/test_glm_head_gpu.vyb
GATE_FULL=1 P6_GPU_TARGET_HEAD=1 GX_DIR=/srv/models/glm53-checkpoint \
  P6_BF16_ATTN=1 P6_BFCACHE_GB=16 SKIP_MTP=1 VRAM_GB=82 \
  bash scripts/tp_pair.sh pair 45 2 gate-batch-head-01
```

### Causal batched target decode

- The older multi-row target path convolved only the first KDA row and
  used a single DSA query to select the history. The Vyb server now
  advances device KDA state and the device DSA cache one row at a time
  within a target batch. Each DSA mask sees the history through its own
  row. Projections and the surrounding target layer retain batch width.
- Teacher-forced target batches support widths up to four and require
  GPU KDA and DSA. The fixed numerical gate also accepts
  `GATE_FULL=1 DECODE_R=2`. It performs one two-row target pass after the
  existing 20-token prefill and emits the same binary trace format as
  two sequential steps. Both ranks must log the two-row capture.
- The server compiled on Godzilla. A CPU fixture used the Vyb batch
  capture writer and the existing native verifier to compare all
  138 tensors per rank with a synthetic sequential trace. Both ranks
  matched exactly. Mock launcher tests covered valid, missing-rank, and
  unsupported batch captures.
- The live gate remains pending while the Sparks serve TensorFold.
  Compare the following two commands with the native verifier. The
  target batch still needs draft acceptance and cache-state commit
  handling before speculative serving can use it.

```sh
GATE_FULL=1 DECODE_R=1 P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
  GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 SKIP_MTP=1 \
  VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 gate-target-seq-01
GATE_FULL=1 DECODE_R=2 P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
  GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 SKIP_MTP=1 \
  VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 gate-target-batch-01
VYBFORGE_GATE_REFERENCE="$PWD/artifacts/tp2/gate-target-seq-01" \
  VYBFORGE_GATE_CANDIDATE="$PWD/artifacts/tp2/gate-target-batch-01" /tmp/vybforge-glm-gate
```

### Speculative target-state rollback

- The KDA preparation and recurrence kernels can read the active bank
  and write the tentative row directly into the alternate bank. Rejection
  keeps the active recurrence and convolution history. Acceptance switches
  banks. The extra bank is allocated for the two-row gate and adds roughly
  291 MiB per rank. It requires no whole-cache copy per target window.
- `GATE_ROLLBACK=1 DECODE_R=2 GATE_FULL=1` runs the 20-token prefill,
  evaluates the first fixture token in a target batch with an intentionally
  wrong second token, retains the first row, and replays the correct
  second token at the original position. KDA discards the tentative bank.
  DSA limits its reads to the logical prefix and overwrites the rejected
  row at the same position. The trace remains comparable with the
  standard two-step sequential capture.
- The server and focused Vyb CUDA test compiled. The CUDA regression
  checks rejection and replay, including unchanged source histories.
  Both Sparks assembled the updated kernels for SM 12.1 with zero spills.
  The CPU bank-mapping fixture passed and a mock launcher rejected a
  missing rollback marker. No full-model rollback check ran while
  TensorFold occupied both GPUs.
- Next connect the native drafter and greedy acceptance decision to
  the two-row target window. Compare actual emitted tokens against
  greedy, in addition to the focused rollback gate.

```sh
GATE_FULL=1 GATE_ROLLBACK=1 DECODE_R=2 P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 \
  P6_GPU_TARGET_HEAD=1 GX_DIR=/srv/models/glm53-checkpoint \
  P6_BF16_ATTN=1 P6_BFCACHE_GB=16 SKIP_MTP=1 VRAM_GB=82 \
  bash scripts/tp_pair.sh pair 45 2 gate-target-rollback-01
VYBFORGE_GATE_REFERENCE="$PWD/artifacts/tp2/gate-target-seq-01" \
  VYBFORGE_GATE_CANDIDATE="$PWD/artifacts/tp2/gate-target-rollback-01" /tmp/vybforge-glm-gate
```

### Native prompt-lookup speculative serving

- `generate=speculative` drafts one token from the longest matching
  suffix of the prompt and committed output. The continuation must
  have already occurred in that history. When a draft is available and
  two output slots remain, the target evaluates the pending and draft
  tokens as a causal two-row batch. It emits the first target
  prediction and emits the second only if the first matches the draft.
- Acceptance switches the KDA bank and advances the logical DSA cache
  by two rows. Rejection leaves the committed bank in place and
  advances by one, so the next append overwrites the rejected row.
  Both ranks derive the same draft and reconcile predictions through
  the batched vocabulary head. The server reports drafted and accepted
  counts. The FFN work cache grows only when its row capacity increases
  and frees the previous allocation before growing.
- The native Vyb draft test passed for order, match, rejection, EOS
  and output budget. Both the server and the benchmark client compiled
  on Godzilla. Loopback tests verified mode selection, complete traces,
  and exact parity across 160 synthetic emitted IDs, and rejected a
  one-token mismatch and an incomplete trace.
- The Sparks still serve TensorFold. Live speculative parity and
  acceptance rates remain pending. Prompt lookup is the drafter on
  this path. The checkpoint MTP layer remains separate.

```sh
"$VYB" --module-path native/tokenizer --module-path native/json \
  native/host/glm_bench.vyb --build /tmp/vybforge-spec-bench
# Use the Spark-native bench executable on Lefty.
for mode in greedy speculative; do
  BENCH_MODE="$mode" BENCH_WORKLOAD=code BENCH_CLIENT=/srv/models/vybforge/glm_bench \
    P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
    GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
    SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 160 "parity-code-$mode-01"
done
VYBFORGE_BENCH_WORKLOAD=code \
  VYBFORGE_BENCH_PARITY_GREEDY="$PWD/artifacts/tp2/parity-code-greedy-01/bench.json" \
  VYBFORGE_BENCH_PARITY_SPECULATIVE="$PWD/artifacts/tp2/parity-code-speculative-01/bench.json" \
  /tmp/vybforge-spec-bench
```

Repeat for math. For the six-trial speed report, set
`VYBFORGE_BENCH_MODE=speculative` and use the existing six-file layout.

### Explicit routed-expert collective stream

- `P6_TP_ASYNC=1` gives each rank a nonblocking NCCL stream and one
  readiness event. The legacy producer stream records the event after
  the routed input is ready. The NCCL stream waits on the event and
  reduces directly from device FFN output into the rank reduction
  buffer. The host expert fallback uploads to the rank buffer and
  uses the same event ordering. The legacy launch path is still
  available for comparison.
- The independent shared expert runs between collective submission
  and result readback. The explicit path waits for the collective
  stream, and rank-split shared mode also orders its next collective
  after the routed one. `SEC_TPRED` identifies the stream and reports
  residual waiting time. Copy, launch, wait, and readback errors now
  fail decode. The launcher requires explicit-stream evidence from
  both ranks when enabled.
- Godzilla compiled the server. A CPU CUDA/NCCL mock verified the
  event dependency, out-of-place reduction arguments, legacy fallback,
  and failed-dependency handling. Mock launcher tests rejected a run
  with missing explicit-stream evidence from either rank.
- The Spark GPUs remain occupied by TensorFold. Run the full numerical
  gate with and without the option before measuring the overlap and
  residual waits with the same benchmark configuration.

```sh
GATE_FULL=1 P6_TP_ASYNC=1 P6_DEVFFN_LAYER=all GX_DIR=/srv/models/glm53-checkpoint \
  P6_BF16_ATTN=1 P6_BFCACHE_GB=16 SKIP_MTP=1 VRAM_GB=82 \
  bash scripts/tp_pair.sh pair 45 2 gate-tp-async-01
```

### Device MoE route selection

- `P6_GPU_ROUTE=1` computes sigmoid scores, corrected top-eight
  selection, and the normalized routing weights in a Vyb GPU kernel.
  Ties prefer lower expert IDs. Each rank caches the correction bias
  by layer. The FFN still receives the ordered route IDs and weights
  through its existing host interface.
- With BF16 gate weights resident, the projection writes logits on
  device for the selector to consume. It reads back only 16 f64 values
  per token row, or 128 bytes. The old full-logit readback was 2,304 bytes.
  When the gate matrix has no BF16 residency, the existing f64
  projection supplies the logits to the GPU selector. The device BF16
  helper now checks its launches and packs each parameter update into
  one CUDA copy.
- Godzilla compiled the server, PTX, and four-row Vyb CUDA regression
  covering bias, high expert IDs, ties across warps, and normalization.
  Both Sparks assembled the router for SM 12.1 with 43 registers,
  8 KiB shared memory, and zero spills. Both still serve TensorFold.
  Live routing parity and speed remain unmeasured.

```sh
make -f native/Makefile VYB="$VYB" "$PWD/native/build/glm_route_select.ptx"
"$VYB" --module-path native/tensor --module-path native/kernels \
  --module-path "$VYB_CUDA_BINDINGS" native/host/test_glm_route_gpu.vyb
GATE_FULL=1 P6_GPU_ROUTE=1 GX_DIR=/srv/models/glm53-checkpoint \
  P6_BF16_ATTN=1 P6_BFCACHE_GB=16 SKIP_MTP=1 VRAM_GB=82 \
  bash scripts/tp_pair.sh pair 45 2 gate-route-gpu-01
```

### Device route-to-FFN handoff

- `P6_GPU_ROUTE_FFN=1` connects the GPU router to the resident FFN for
  single-row decode with BF16 router weights and complete eager expert
  residency. The route selection stays on device. A Vyb kernel packs
  rank-local experts in ascending ID order with the existing empty-slot
  sentinel. The FFN reads the activation already uploaded by the router.
  Parameter-block addresses remain stable for graph replay.
- A host precheck verifies all nine tensors for every expected local
  expert and verifies that peer slots are empty. The existing host
  dispatch remains available for incomplete residency, multi-row batches,
  and other unsupported cases. Invalid device routes propagate through
  the checked combine and fail decode. The original EXL3 combine ABI
  remains available for existing callers.
- The server and GPU pack regression compiled on Godzilla. The CPU
  residency precheck passed striped and custom ownership cases and
  rejected missing or unexpected entries. Both Sparks assembled the
  pack and checked combine for SM 12.1 with zero spills. GPU runtime
  parity and timing remain pending while TensorFold holds both devices.

```sh
make -f native/Makefile VYB="$VYB" \
  "$PWD/native/build/glm_route_select.ptx" "$PWD/native/build/exl3mv.ptx"
"$VYB" --module-path native/tensor --module-path native/kernels \
  --module-path "$VYB_CUDA_BINDINGS" native/host/test_glm_route_gpu.vyb
GATE_FULL=1 P6_GPU_ROUTE=1 P6_GPU_ROUTE_FFN=1 P6_DEVFFN_LAYER=all \
  GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
  SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 gate-route-ffn-01
```

Compare with an otherwise identical capture using `P6_GPU_ROUTE_FFN=0`.

### Resident FFN for target batches

- The device router can now feed up to four rows into the resident FFN.
  Decode reuses one FFN workspace in row order and redirects each
  combine into a distinct row of a persistent 128 KiB output buffer.
  The same device parameter-block addresses support graph replay.
  Rank coordination reduces the complete batch in one operation.
- The single-row and host-route paths retain their existing result
  buffer. Switching widths rebinds the destination. Device route
  failures are checked for every row after reduction. Incomplete
  residency still uses the host dispatch path.
- Godzilla compiled the server. A CPU fixture exercised the actual
  Vyb dispatch with widths two, one, and four, verifying all row
  addresses and reuse of one output allocation. A launcher mock
  rejected single-row evidence in a two-row numerical trial.
  TensorFold still occupies both Sparks, so the CUDA parity and
  throughput remain unverified.

```sh
GATE_FULL=1 DECODE_R=2 P6_GPU_ROUTE=1 P6_GPU_ROUTE_FFN=1 P6_DEVFFN_LAYER=all \
  P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 P6_TP_ASYNC=1 \
  GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
  SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 gate-dffn-batch-01
```

Use an otherwise identical run with `P6_GPU_ROUTE_FFN=0` as the batch
reference. Enable `P6_DFFN_GRAPH=1` in a separate candidate to isolate
any graph effect.

### Device shared expert

- Opt in with `P6_GPU_SHARED=1` to run the resident BF16 shared
  expert on the GPU. Gate and up projections reuse the same cast.
  The Vyb SwiGLU kernel preserves the asymmetric clamp, and the
  down projection joins the routed reduction before the engine
  reads back the MLP batch. The host still applies the residual.
- With `P6_TP_ASYNC=1`, shared computation uses the legacy CUDA
  stream while the routed reduction runs on the nonblocking NCCL
  stream. The combine waits for the reduction. The launcher checks
  for shared-expert dispatch on each rank when enabled.
- Godzilla built the server and the Vyb GPU regression as AOT
  objects. Both Sparks assembled the kernels for SM 12.1. The
  SwiGLU and combine used 24 and 12 registers, with zero spills.
  The Vyb NaN inequality regression passed on compiler commit
  `49c77d34`. Lefty and Righty were still running TensorFold
  (PIDs 2691365 and 1915987), with 13,411,504 and 12,108,652 kB
  of available memory. GPU execution and timing are pending.

```sh
make -f native/Makefile VYB="$VYB" VYBDIR="$VYB_DIR" \
  "$PWD/native/build/glm_shared_ffn.ptx"
"$VYB" --module-path native/tensor --module-path native/kernels \
  --module-path "$VYB_CUDA_BINDINGS" native/host/test_glm_shared_gpu.vyb
GATE_FULL=1 P6_GPU_SHARED=1 P6_TP_ASYNC=1 GX_DIR=/srv/models/glm53-checkpoint \
  P6_BF16_ATTN=1 P6_BFCACHE_GB=16 SKIP_MTP=1 VRAM_GB=82 \
  bash scripts/tp_pair.sh pair 45 2 gate-shared-device-01
```

Run the same full gate with `P6_GPU_SHARED=0` for the reference capture
and compare both ranks with the native numerical verifier. Repeat at
`DECODE_R=2` before testing speculative serving.

### Failed staging could launch stale code

- The launcher now aborts before rank startup if a required remote
  directory, source copy, or PTX copy fails. It also rejects a missing
  local shared FFN PTX when the GPU shared path is enabled. Checkpoint
  index-cache seeding remains optional.
- `bash -n scripts/tp_pair.sh` passed. A shell fixture ran the actual
  `stage` function with mocked SSH and rsync. It accepted clean staging
  and rejected a missing local PTX, Righty's module copy failure, and
  Righty's PTX copy failure. No remote GPU job was started by the fixture.

### GPU occupancy preflight

- Every pair launch now checks both GPUs before staging and again
  immediately before launch. Single mode checks its execution GPU on
  Lefty. The preflight fails closed if SSH or the driver query fails,
  and retains the process checks for models still initializing.
- A shell mock accepted empty and whitespace-only GPU process lists,
  rejected two compute PIDs on Righty, rejected a failed GPU query,
  and retained the TensorFold process guard. `bash -n` passed.
  Read-only live probes found TensorFold GPU PIDs 2691365 on Lefty and
  1915987 on Righty. Available RAM was 13,408,348 and 12,177,524 kB.

### Pin the rank compiler used for verification

- The installed `/srv/models/vybforge/vyb` executable differs between
  Lefty and Righty. Lefty reported SHA-256
  `360ba4d9625034c3a28f0e7fb4ad09af69d3192d72c6d0870d421dcfa8d384ec`
  and Righty reported
  `e6f30fa28d638277c27a622ef69c5cc88fca85ba8444ae211aac587967ce8a1d`.
  The hashes do not establish whether either executable contains the
  compiler fixes used by the numerical gate.
- Pair and single launchers accept `TP_VYB_DIR` (absolute path to the
  same Spark-native Vyb package staged on each relevant node) and
  `TP_VYB_SHA256` (SHA-256 of its `build/vyb`). The rank uses the
  package's `stdlib` and `bindings/cuda` and refuses to run on a
  compiler hash mismatch. Every rank logs the binary hash and effective
  library paths even when using the historical fallback.
- A test with a fake compiler verified matching-hash startup with the
  selected import paths, mismatch refusal, and quoting of the path
  forwarded through SSH. Both launchers passed `bash -n`.

For a release trial, build Vyb for AArch64 from
`49c77d345f3a2ccbbb2af02cf329ab7762ee8022` or a tested descendant and
stage that same build with its stdlib and CUDA bindings at a dedicated
path on both Sparks. Set the pin before running the documented reference,
candidate and serving commands. Record the Vyb source commit alongside
the VybForge commit and retain each rank's `TP_TOOLCHAIN` line.

```sh
export TP_VYB_DIR=/srv/models/vybforge/toolchains/vyb-49c77d34
pin=$(sha256sum < "$SPARK_VYB_ARTIFACT/build/vyb")
export TP_VYB_SHA256="${pin%% *}"
```

### Keep decode layer probes behind profiling

- Greedy and speculative serving now skip the diagnostic 16,384-entry
  vector scan, allocator trim, RSS read, and adjacent layer timing logs.
  The scan result was unused. Disabled digests now skip the empty
  output write and chain-string append. Teacher-forced requests retain
  the probes. Set `P6_LAYER_PROFILE=1` to restore them in serving.
  Prefill memory management and final rank memory capture are unchanged.
- Godzilla's pinned Vyb compiler emitted an optimized server object.
  A CPU-only Vyb fixture called the production scan 7,200 times for
  117,964,800 vector gets and measured 95 ms on Godzilla. This is the
  scan in isolation. No Spark throughput measurement was taken.
- Compare speculative serving with `P6_LAYER_PROFILE=0` and `1`
  after the numerical gate. Record rank memory peaks in both runs.

### Complete the clean Spark decode assets

- A clean worktree had no `bf16.ptx` or `exl3dq.ptx`, and the pair
  launcher did not stage the checked-in `native/exl3/map.bin`. A
  server startup could therefore depend on stale assets already on
  the Sparks. Build the complete server set, including the fused
  EXL3 modules and their shared-memory sizes, with:

  ```sh
  make -j2 -f native/Makefile VYB="$VYB" VYBDIR="$VYB_DIR" glm53-ptx
  ```

- The launcher checks the local map and mandatory startup PTX,
  then uses checksummed rsync for the map to both ranks. A shell
  fixture rejected a missing map, missing PTX, and a failed map
  transfer. It verified the bytes sent to both rank destinations.
- From an empty output directory, Godzilla's pinned compiler built
  all 13 server modules. Each Spark assembled all 13 with
  `/usr/local/cuda/bin/ptxas -arch=sm_121` in private temporary
  directories. TensorFold still occupied the GPUs during the check.
  No inference ran. Next, use these clean assets and a pinned native
  compiler for the eager reference and optimized candidate gates.

### Frame the TP rank exchange

- Rank 1 reads exactly 128 rendezvous bytes before calling NCCL.
  A single TCP read could previously return part of a valid NCCL
  ID. Rank 0 checks the UID send and full forwarded request.
  The control sockets use a 600-second I/O timeout.
- For greedy and speculative requests, rank 0 waits for rank 1's
  complete HTTP acknowledgment before it logs success or emits the
  client's done record. A short reply, disconnect, timeout, or error
  response invalidates the trial. The launcher includes those
  failures in its summary.
- Godzilla built the optimized server object with Vyb `49c77d34`.
  An AOT Vyb loopback fixture imported the production wire helper.
  It round-tripped a 128-byte UID containing NUL and high-bit
  bytes in four writes at offsets 1, 31, and 127. It rejected EOF
  or a 350 ms test timeout after receiving only 80 UID bytes,
  accepted a fragmented completion response, and rejected early EOF
  and a same-length HTTP 500 response. No CUDA or NCCL job ran.
- Live confirmation remains the full two-rank numerical capture,
  followed by one streamed serving trial to confirm both ranks
  complete before the native client accepts the trace.

### Widen embedding rows on the host

- With `P6_HOST_EMBED=1`, native Vyb widens the embedding rows from
  BF16 to f64 directly in host memory, for prefill and decode. This
  removes the embedding upload, conversion kernel, device allocation
  and download from each iteration. Checkpoint reads and token order
  remain the same. Both ranks must log that they used this path.
- An optimized AOT fixture on Godzilla matched all 65,280 finite
  encodings, including both signed zeros and subnormals, and an
  8,192-element two-row batch bit for bit against a reference formed by
  shifting each BF16 encoding into f32 and widening to f64. It rejected
  a wrong shape, NaN and infinity. A 2,000-batch CPU conversion loop
  took 216 ms on Godzilla. The optimized server object compiled.
- The fixture also reproduced eager evaluation of Boolean operands
  with Vyb `49c77d34`: a conditional write on the right of `&&`
  ran in all 2,000 iterations. The measurement above uses a nested
  condition so exactly one output is written.
- After the GPU pair is free, compare the full numerical capture
  with an otherwise identical run at `P6_HOST_EMBED=0`. Repeat at
  `DECODE_R=2` and use `SEC steppre` to compare embedding time.

### Fail fast for dependent CUDA operations

- The pinned compiler evaluates both operands of Boolean operators.
  The shared FFN setup and BF16 projection paths now check each
  copy, fence and launch before starting dependent CUDA work.
- A CPU-only Vyb mock extracted the production helper bodies. Before
  this fix, an upload failure at operation 1 still ran 20 operations.
  After the fix, forcing each of the 20 dispatch failures, two
  combine failures and seven BF16 projection failures stopped at
  the failing operation. Successful dispatch and combine retained
  the expected destinations and counts. The full server compiled.
- Both Spark GPUs were occupied by TensorFold, at PIDs 2691365
  and 1915987. No model job ran.

### Fix the Vyb compiler's eager Boolean evaluation

- Compiler commit `d78b0f697228666eb7c50e8bbc10efc8ac4278c2` on
  `rickenator/Vyb:codex/multiline-borrow` makes `&&` and `||`
  short-circuit. The older compiler called the actual
  `glm_gate_write` helper even when `gate_capture` was false.
  On the fixed compiler, disabled capture wrote no file and
  enabled capture wrote exactly one 8-byte element. The existing
  explicit checks in the dependent shared FFN CUDA calls remain.
- The focused regression failed on `49c77d34` and passed in JIT
  and AOT after the fix. The canonical Vyb runner passed 17
  expression, 74 ownership and 9 type tests. The same runner on
  the older compiler failed the new test and passed the other 99.
- Godzilla incrementally rebuilt the x86-64 compiler and emitted the
  optimized server object with it. A fresh `glm53-ptx` output
  directory produced all 13 modules, which both Sparks assembled
  with `/usr/local/cuda/bin/ptxas -arch=sm_121`. The native
  benchmark client passed loopback streaming for greedy and
  speculative mode and rejected a missing completion record.
- Build the native AArch64 compiler from this Vyb commit for the
  next pinned pair gate and benchmark. TensorFold still occupies
  both GPUs. The full checkpoint gate, speculative token parity
  and 45 tokens/s target remain unverified.

### Pinned native AArch64 compiler and client staged

- Built from clean `git archive` snapshots of Vyb
  `d78b0f697228666eb7c50e8bbc10efc8ac4278c2` and VybForge
  `57a2382470666f4c394986a1c9bec56e7e6b23b7` on Lefty.
  The latter is the source of the benchmark client.
- The CPU-only build ran at nice 19 with two workers. It used the
  existing LLVM 18.1.3, Catch2, libffi and terminfo files. The first
  CMake checks needed explicit dependency paths, and the completed
  build required no packages or system configuration changes.
- The same compiler, stdlib, CUDA bindings, and benchmark client are
  staged under `/srv/models/vybforge/toolchains/vyb-d78b0f69` on
  both Sparks. Each node verified the executable hashes below and
  passed the Vyb short-circuit and NaN regressions. A Lefty loopback
  smoke test passed with 160 received and 144 measured synthetic
  tokens. That test is only client validation.

```sh
cmake -S "$VYB_DIR" -B "$VYB_DIR/build" -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_DIR="$HOME/vybdeps/llvm18/usr/lib/llvm-18/lib/cmake/llvm" \
  -DCatch2_DIR="$HOME/vybdeps/catch2/lib/cmake/Catch2" \
  -DFFI_LIBRARIES=/usr/lib/aarch64-linux-gnu/libffi.so.8 \
  -DTerminfo_LIBRARIES=/usr/lib/aarch64-linux-gnu/libtinfo.so.6 \
  -DVYB_BINDGEN_LIBCLANG=OFF -DVYB_USE_OPENSSL=OFF -DVYB_USE_QT5=OFF
nice -n 19 cmake --build "$VYB_DIR/build" --target vyb --parallel 2
# Run from the VybForge source root to build the client.
VYB_STDLIB="$VYB_DIR/stdlib" "$VYB_DIR/build/vyb" \
  --module-path native/tokenizer --module-path native/json \
  native/host/glm_bench.vyb --build /tmp/glm_bench
```

Set these launch pins on Godzilla before running the documented
reference, candidate, and serving launches.

```sh
export TP_VYB_DIR=/srv/models/vybforge/toolchains/vyb-d78b0f69
export TP_VYB_SHA256=6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f
export BENCH_CLIENT="$TP_VYB_DIR/glm_bench"
# BENCH_CLIENT SHA-256: 6f22190290fbc480f6d6606a5dcbf72fe24846ad1ca6fd52055d240ad3b60385
```

### Queue FFN graph replay on the producer stream

- With `P6_DFFN_GRAPH=1 P6_DFFN_GRAPH_ASYNC=1`, the graph is still
  captured on a separate stream. Replay is enqueued on the legacy
  stream alongside route packing and parameter writes. The existing
  readiness event is recorded on that stream before the nonblocking
  NCCL reduction consumes the output. This removes the graph
  launcher's explicit host wait. The blocking replay remains the
  default for A/B testing.
- The server and CUDA regression compiled on Godzilla. A CPU-only
  Vyb mock exercised the actual replay body and verified one
  capture, the reference wait, legacy-stream queueing, and a failed
  launch. The GPU test additionally queues two replays with
  different mutable parameters before reading either result.
- Run the GPU regression, then the pinned 45-layer full gate at
  `DECODE_R=1` and `DECODE_R=2` before serving. Compare otherwise
  identical runs with `P6_DFFN_GRAPH_ASYNC=0` and `1`.

### Keep FFN expert pointer tables resident across decode passes

- With `P6_DFFN_TABLE_CACHE=1`, a rank keeps up to 45 packed
  expert pointer tables in one 933,120-byte device allocation.
  Each table is packed and uploaded on first use. A warm layer
  selects its table with a 20,736-byte device copy enqueued on the
  legacy stream. It keeps the active address captured by the FFN
  graph and avoids rebuilding and uploading 2,592 pointers.
- A slab base or committed-extent change invalidates the cached
  layers. An upload or copy failure propagates through the
  existing FFN setup check. The pair launcher requires actual
  cache reuse on both ranks when enabled.
- A CPU-only Vyb mock executed the production helper bodies and
  verified slot layout, two-layer reuse, stable graph address,
  slab base and extent invalidation, copy and upload failures, and
  the uncached path. Both Spark CUDA drivers export the async
  copy entry point. Godzilla compiled the optimized x86-64 server,
  and Lefty compiled the checksum-matched source to an optimized
  AArch64 object using the pinned `d78b0f69` Vyb package.
- TensorFold still occupies both GPUs. Run a pinned full gate
  with the cache off and on, then compare prefill and decode
  timing across the two modes. No live throughput has been measured.

```sh
for cache in 0 1; do
  GATE_FULL=1 P6_DFFN_TABLE_CACHE="$cache" P6_DEVFFN_LAYER=all \
    P6_GPU_ROUTE=1 P6_GPU_ROUTE_FFN=1 P6_TP_ASYNC=1 \
    P6_DFFN_GRAPH=1 P6_DFFN_GRAPH_ASYNC=1 \
    GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
    SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-ffn-tables-$cache"
done
```

### Reuse the packed router's activation in the shared expert

- With `P6_GPU_MOE_REUSE=1`, packed routing leaves the normalized
  activation in the BF16 projection workspace. The resident routed
  FFN uses a separate arena. Shared gate and up projections can
  consume the same f32 activation without a second host-to-device
  copy or cast. The shared down projection still casts its SwiGLU
  input. Host-routed expert dispatch and incomplete residency keep
  the normal activation preparation path.
- Godzilla compiled the full optimized server. The production
  shared-expert dispatch passed a CPU-only Vyb fixture on Godzilla
  and Righty with the pinned compiler. The mock checked both output
  addresses and projection order, verified one fewer copy and cast
  with reuse, and verified that a failed fallback upload stops
  before projection. The pair launcher requires reuse evidence
  for the requested decode width from both ranks.
- TensorFold remained active on both GPUs. Compare against the
  same full reference with reuse disabled before measuring math
  or code serving. Run for both values of `DECODE_R`.

```sh
for rows in 1 2; do
  for reuse in 0 1; do
    GATE_FULL=1 DECODE_R="$rows" P6_GPU_MOE_REUSE="$reuse" \
      P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
      P6_GPU_ROUTE=1 P6_GPU_ROUTE_FFN=1 P6_GPU_SHARED=1 \
      P6_DEVFFN_LAYER=all P6_TP_ASYNC=1 \
      GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
      SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-moe-reuse-$rows-$reuse"
  done
done
```

### Skip immutable MoE checkpoint metadata on warm layers

- With `P6_MOE_RESIDENT_META=1`, a packed router with a resident
  correction bias bypasses the route weight and bias lookup. The
  shared expert bypasses its lookup when all three packed weights
  are resident. Both use the existing BF16 allocation and keys.
  Partial residency and host routing still resolve the needed
  metadata. No GPU memory is added. Both ranks must report a warm
  layer that bypassed both lookups when this option is enabled.
- A CPU-only Vyb mock ran the production metadata blocks and
  verified warm reuse, cold bias, one missing shared tensor,
  refused residency, the disabled mode, and host routing.
  Godzilla compiled the full optimized server.
- A separate optimized Vyb microbenchmark ran the exact
  `gx_resolve_tab` helper and tensor names on the existing Godzilla
  `~/Projects/VybForge/native/out/gx_tabs.cache`. It resolved 5,040
  groups in 3,219 ms, about 53.7 ms for two lookups across 42 MoE
  layers. This measures CPU metadata work on Godzilla. No live
  Spark throughput measurement was taken.
- TensorFold still occupies both GPUs. Use the existing pinned
  full numerical gate and compare `P6_MOE_RESIDENT_META=0` and
  `1` with `P6_GPU_ROUTE=1 P6_GPU_SHARED=1` and the same residency
  budget. Compare serving only after both ranks pass the gate.

### Cache the MoE hyperconnection constants in the request

- With `P6_MOE_HC_CACHE=1`, each layer reads its immutable BF16
  post-normalization weight and the two f32 hyperconnection tensors
  once. Warm decode reuses the host vectors, removing two checkpoint
  reads, a CUDA dequantization and an f64 download per MoE layer.
  The request owns the cache and only complete entries are stored.
- At 42 MoE layers the stored value payload is 1,385,328 bytes per
  rank, plus container overhead. There is no new CUDA allocation
  for the cache itself. The same constants feed the reference
  arithmetic and the disabled mode keeps the existing loading path.
- The CPU-only Vyb fixture ran on Godzilla and Lefty with the
  pinned compiler. It checked 400 warm accesses, independent layer
  entries and caller mutation, incomplete source or download results,
  retry after failure, and disabled-mode reads and CUDA calls.
- Both Spark GPUs remained occupied by TensorFold. With the pinned
  launcher, compare the full numerical gate at `P6_MOE_HC_CACHE=0`
  and `1` at otherwise identical settings. Each enabled rank must
  log a warm cache hit. Then compare the `SEC moestage` preparation
  counters and actual code and math decode throughput.

The full server compiled on Godzilla to an optimized x86-64 object
at `/tmp/vybforge-moe-hc-cache-server.o`.

```sh
for enabled in 0 1; do
  GATE_FULL=1 P6_MOE_HC_CACHE="$enabled" P6_DEVFFN_LAYER=all \
    P6_GPU_ROUTE=1 P6_GPU_ROUTE_FFN=1 P6_GPU_SHARED=1 P6_TP_ASYNC=1 \
    GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
    SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-moe-hc-cache-$enabled"
done
```

### Fuse the MoE sum and its residual update

- With `P6_GPU_MOE_HC=1`, the TP=2 resident routed and shared
  branches feed the NCCL result and shared output into one Vyb
  kernel. It adds the expert outputs and applies the four
  hyperconnection streams in reference order. The host reads back
  the completed residual streams for the next layer.
- This is an A/B path. A one-row layer crosses the current host
  boundary with 128 KiB of residual input and 128 KiB of result,
  plus the coefficients. The baseline reads 32 KiB of MoE output
  and applies the residual on the CPU. The new work area is
  1,049,344 device bytes per rank. Measure this boundary before
  considering the option a speedup.
- A CPU-only Vyb test executed the exact kernel body for one, two
  and four rows. Every coordinate matched an independent host
  reference, including a test that an invalid routed value
  propagates into its row's first output. A dispatch mock checked
  packed offsets, operation order and early failures.
- The full server compiled on Godzilla. Both Sparks assembled the
  revised kernel for SM 12.1 with 38 registers, no stack and no
  spills. The GPUs were still occupied by TensorFold.
- Rebuild `glm53-ptx`, then run the pinned full numerical gate
  at widths 1 and 2 with `P6_GPU_MOE_HC=0` and `1`. Both ranks
  must log the requested width on the enabled path. Compare
  `SEC_TPRED` and total served token time.

```sh
for rows in 1 2; do
  for fused in 0 1; do
    GATE_FULL=1 DECODE_R="$rows" P6_GPU_MOE_HC="$fused" \
      P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
      P6_GPU_ROUTE=1 P6_GPU_ROUTE_FFN=1 P6_GPU_SHARED=1 \
      P6_DEVFFN_LAYER=all P6_TP_ASYNC=1 \
      GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
      SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-gpu-moe-hc-$rows-$fused"
  done
done
```

### Batch DSA's projections from the same normalized activation

- With `P6_DSA_PROJ_BUNDLE=1` and all five BF16 weights resident,
  DSA's q_a, latent KV, index key, index gate and index weight
  projections use one input upload and f32 cast. The same packed
  BF16 projections write separate contiguous segments of a
  74,752-byte persistent device workspace. The server reads them
  back together before the existing normalization and causal
  attention paths.
- This eliminates four input uploads, four casts and four output
  readback calls per eligible DSA layer. Total output bytes are the
  same. A missing weight or the one-row device RMS path retains
  its existing projection sequence. A failed launch does not
  continue from partial output. Both ranks must report the
  requested row width if enabled.
- CPU mocks using the production dispatch and serving selection
  verified offsets and slicing at widths one and two, allocation
  reuse, transfers, error handling and ineligible-path selection.
  Righty's pinned AArch64 compiler also passed the dispatch
  fixture. Godzilla compiled the optimized server.
- TensorFold still occupied both Spark GPUs. Compare the pinned
  gate and serving times with the same weight budget and
  `P6_DSA_PROJ_BUNDLE` as the changed variable. Keep
  `P6_DEVRMS=0` for this comparison.

```sh
for rows in 1 2; do
  for bundled in 0 1; do
    GATE_FULL=1 DECODE_R="$rows" P6_DSA_PROJ_BUNDLE="$bundled" P6_DEVRMS=0 \
      P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
      P6_GPU_ROUTE=1 P6_GPU_ROUTE_FFN=1 P6_GPU_SHARED=1 \
      P6_DEVFFN_LAYER=all P6_TP_ASYNC=1 \
      GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
      SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-dsa-proj-$rows-$bundled"
  done
done
```

### Keep KDA q/k/v projections on the device through recurrence

- With `P6_KDA_PROJ_DEVICE=1` and all three packed KDA projection
  weights resident, BF16 q/k/v write directly into the device
  recurrence scratch. The normalized input is uploaded once, and
  decoding reads back the recurrent result. Existing decay and beta
  inputs still come from the host. A missing packed weight keeps the
  original projection path.
- One-row decode removes three q/k/v downloads and the corresponding
  three uploads, 192 KiB per direction per layer, and shares its
  activation cast. Two-row decoding submits projections and recurrence
  in causal row order, then reads both recurrent outputs together. It
  uses 128 KiB of additional device scratch and more projection launches
  than the two-row host staging path. Measure the two widths separately.
- Both paths share the existing recurrence submission and address
  selection. The second row uses the tentative bank when requested.
  Godzilla and Lefty passed a CPU mock of the production helpers
  covering both bank directions, transfer addresses and counts,
  persistent output reuse, and early failure. No GPU workload ran.

```sh
for rows in 1 2; do
  for enabled in 0 1; do
    GATE_FULL=1 DECODE_R="$rows" P6_KDA_PROJ_DEVICE="$enabled" \
      P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
      GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
      SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-kda-proj-$rows-$enabled"
  done
done
```

Repeat the two-row candidate with `GATE_ROLLBACK=1`, compare
to the one-row reference, and then test greedy and speculative
serving. TensorFold still occupies both Spark GPUs.

Godzilla compiled the complete server with the pinned compiler to
`/tmp/vybforge-kda-proj-device-final.o`.

### Keep KDA's gated normalization and output projection on device

- With `P6_KDA_OUTPUT_DEVICE=1` and `P6_KDA_PROJ_DEVICE=1`,
  eligible layers hand their recurrence output to a Vyb gated RMS
  kernel and the existing packed BF16 output projection.
  The result readback is the projected hidden vector. This removes
  a 64 KiB recurrent-output download per row and the host norm.
  The output gate still comes from the host. Norm weights are
  uploaded once per KDA slot. The extra device arena is 373,888 bytes.
- The f64 RMS reduction is a tree. It changes addition order
  relative to the scalar reference, so use the numerical tolerance
  gate and then verify greedy and speculative token streams.
- A CPU dispatch mock verified one and two rows, tensor offsets,
  one-time weight loads, a failed gate upload, and readback size.
  The Vyb GPU regression now includes an independent sequential
  reference for two rows and an all-zero head. Godzilla compiled
  the regression and full server. Both Sparks assembled the kernel
  for SM 12.1 with 40 registers and no spills. Runtime validation
  remains pending while TensorFold occupies the pair.

```sh
make -f native/Makefile VYB="$VYB" VYBDIR="$VYB_DIR" glm53-ptx
"$VYB" --module-path native/tensor --module-path native/kernels \
  --module-path "$VYB_DIR/bindings/cuda" native/host/test_kda_decode_gpu.vyb
for rows in 1 2; do
  for enabled in 0 1; do
    GATE_FULL=1 DECODE_R="$rows" P6_KDA_OUTPUT_DEVICE="$enabled" \
      P6_KDA_PROJ_DEVICE=1 P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
      GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
      SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-kda-output-$rows-$enabled"
  done
done
```

### Keep both KDA gate projections on the device

- With `P6_KDA_GATE_DEVICE=1`, an eligible KDA output reads the
  normalized input retained by the Q/K/V device recurrence path.
  The two existing BF16 gate GEMMs stage their intermediate in
  the gated RMS scratch, then feed the full gate directly to the
  device norm. This removes the gate intermediate and full gate
  readbacks and their return uploads. The existing KDA output
  workspace is sufficient.
- The serving path still uses the existing gate when either
  packed weight is unavailable or when BF16 differential checking
  is requested. Both pair logs must show device gate execution
  at the requested decode width.
- A CPU dispatch fixture passed with the pinned Vyb compiler on
  Godzilla and Righty. It checked one and two rows, the retained
  input and scratch offsets, no host gate upload in device mode,
  the original host-fed gate, mismatched weights, and insufficient
  BF16 workspace. TensorFold still occupied both GPUs.

```sh
for rows in 1 2; do
  for enabled in 0 1; do
    GATE_FULL=1 DECODE_R="$rows" P6_KDA_GATE_DEVICE="$enabled" \
      P6_KDA_PROJ_DEVICE=1 P6_KDA_OUTPUT_DEVICE=1 P6_GPU_KDA=1 \
      P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
      GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
      SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-kda-gate-$rows-$enabled"
  done
done
```

The complete server compiled on Godzilla to
`/tmp/vybforge-kda-gate-device-final.o`. Speed and numerical
acceptance are measured on Lefty and Righty together in TP=2.

### Keep KDA decay in recurrence scratch

- With `P6_KDA_DECAY_DEVICE=1` and `P6_KDA_PROJ_DEVICE=1`, resident
  BF16 decay projections reuse the Q/K/V input cast. The existing
  output scratch holds the small f_a intermediate until f_b
  writes decay into the recurrence input. This removes both
  decay downloads and their return uploads. The beta input
  still comes from the host. Missing weights and BF16 differential
  checking retain the host-fed path.
- Godzilla compiled the full server. The Vyb dispatch fixture
  passed on Godzilla and Lefty with the pinned compiler. It
  verified one and two rows, retained input, speculative-bank
  selection, host fallback, and rejection of a failed decay
  projection before recurrence starts. The GPUs remained occupied
  by TensorFold. Measure the two-row tradeoff because the device
  path projects decay separately for each row.

```sh
for rows in 1 2; do
  for decay in 0 1; do
    GATE_FULL=1 DECODE_R="$rows" P6_KDA_DECAY_DEVICE="$decay" \
      P6_KDA_PROJ_DEVICE=1 P6_KDA_OUTPUT_DEVICE=1 P6_KDA_GATE_DEVICE=1 \
      P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
      GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
      SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-kda-decay-$rows-$decay"
  done
done
```

### Keep raw KDA beta on the device

- With `P6_KDA_BETA_DEVICE=1` and the device Q/K/V path active,
  a native Vyb kernel uses the retained f64 input and existing
  resident beta matrix. Each head preserves the reference dot
  product order and writes directly to the recurrent beta input.
  This removes the host-mediated beta projection and its two
  context fences, temporary allocations, result download, and
  return upload. A persistent 72-byte parameter block is added.
- Godzilla compiled the server. The exact kernel body matched the
  scalar result for all 64 heads in a CPU fixture, including
  NaN-filled output storage. The dispatch mock passed on Godzilla
  and Righty. It verified the f64 input offsets, no beta upload,
  and ordered speculative recurrence. Both Sparks assembled the
  kernel with 40 registers and no spills. TensorFold still occupied
  the GPUs, so no live numerical or speed gate ran.

```sh
make -f native/Makefile VYB="$VYB" VYBDIR="$VYB_DIR" glm53-ptx
for rows in 1 2; do
  for beta in 0 1; do
    GATE_FULL=1 DECODE_R="$rows" P6_KDA_BETA_DEVICE="$beta" \
      P6_KDA_PROJ_DEVICE=1 P6_KDA_OUTPUT_DEVICE=1 P6_KDA_GATE_DEVICE=1 \
      P6_KDA_DECAY_DEVICE=1 P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
      GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
      SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-kda-beta-$rows-$beta"
  done
done
```

### Project both KDA rows together before recurrence

- With `P6_KDA_PAIR_PROJ=1`, a two-row device KDA window submits
  each resident BF16 Q/K/V matrix once for both tokens. If device
  decay is enabled, its two matrices are batched as well. A Vyb
  staging kernel copies the selected row into recurrence scratch
  before each causal update. The temporary allocation is 526,464
  device bytes per rank. Single-row decode keeps its direct path.
- The production dispatch mock verified one projection per weight,
  one input upload, both staging operations, the expected tentative
  bank, and no recurrence on projection failure. The exact staging
  kernel body passed a CPU memory test for both rows, three and four
  fields, and bounds. The optimized server compiled, and both Sparks
  assembled the staging kernel with 40 registers and no spills.
- Both installed GPUs were occupied by TensorFold. Measure the two
  added staging launches and device copies against the reduction in
  weight reads. Positive evidence requires the numerical gate,
  rejection and replay parity, and actual two-row serving on each rank.

```sh
make -f native/Makefile VYB="$VYB" VYBDIR="$VYB_DIR" glm53-ptx
for paired in 0 1; do
  GATE_FULL=1 DECODE_R=2 P6_KDA_PAIR_PROJ="$paired" \
    P6_KDA_PROJ_DEVICE=1 P6_KDA_OUTPUT_DEVICE=1 P6_KDA_GATE_DEVICE=1 \
    P6_KDA_DECAY_DEVICE=1 P6_KDA_BETA_DEVICE=1 P6_GPU_KDA=1 \
    P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
    GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
    SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-kda-pair-proj-$paired"
done
```

### Read both DSA attention rows back together

- With `P6_DSA_PAIR_MLA=1`, the two-row device MLA path uses
  separate output slots and one final download. It uploads rows
  directly from the existing host vectors rather than allocating
  six slices per row. The immutable pooling coefficients upload
  once per pair. Added device storage is 256 KiB per rank.
- The two rows keep distinct causal cache lengths. The first
  append and score launch before the second append, including at
  a pooling boundary. Both paths share the same existing GPU
  operations and numerical parameters.
- Godzilla compiled the optimized server. The CPU dispatch fixture
  passed on Godzilla and Lefty. It checked both cache positions,
  launch order, independent output addresses, one download, first
  row failure, and the single-row path. TensorFold still occupied
  both GPUs, so actual model parity and throughput are pending.

```sh
for paired in 0 1; do
  GATE_FULL=1 DECODE_R=2 P6_DSA_PAIR_MLA="$paired" \
    P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
    GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
    SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-dsa-pair-$paired"
done
```

Repeat for the rollback fixture and speculative serving while
checking both rank logs for the two-row execution marker.

### Keep DSA attention output on the device through projection

- With `P6_DSA_OUTPUT_DEVICE=1`, a device MLA result with a resident
  BF16 output matrix feeds the existing Vyb BF16 cast and projection
  on the same stream. The server downloads the projected hidden
  vector for the next stage. It avoids downloading and re-uploading
  the 128 KiB attention result per row. The projected output workspace
  is 64 KiB per rank. Two-row mode uses the paired MLA output slots.
- The CPU fixture passed on Godzilla and Righty with the pinned Vyb.
  It verified one- and two-row result addresses, causal cache appends,
  no readback before the projection, a single projected readback,
  failed cast behavior and the original host-fed output. The full
  server compiled on Godzilla. TensorFold still occupied both GPUs.

```sh
for rows in 1 2; do
  for output in 0 1; do
    GATE_FULL=1 DECODE_R="$rows" P6_DSA_PAIR_MLA="$((rows - 1))" P6_DSA_OUTPUT_DEVICE="$output" \
      P6_GPU_KDA=1 P6_GPU_DSA_MLA=1 P6_GPU_TARGET_HEAD=1 \
      GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 \
      SKIP_MTP=1 VRAM_GB=82 bash scripts/tp_pair.sh pair 45 2 "gate-dsa-output-$rows-$output"
  done
done
```

Run the pinned parity and serving benchmarks on Lefty and Righty
before attributing any speed gain to this path.

### First live 45-layer run and eager checkpoint cache pressure

- After the user released both nodes, Docker stopped the two TensorFold
  containers. Each node then reported about 116 GiB available. Rebuilt
  all 13 PTX modules and ran `73470ee3955444171bc9f14ef97895f73bd1670f`
  from the pinned toolchain with the eager reference configuration below.
- `artifacts/tp2/live-73470ee-ref-01` holds the raw logs and 138 numeric
  tensors per rank. Both ranks matched `9b68b010ba055641bc5af083c1086196`.
  The numeric verifier accepted every tensor in a self-comparison.
  The warm teacher-forced step took 29,211 ms on Lefty and 29,102 ms on
  Righty. This run did not measure streamed token throughput.
- The 82 GiB slab held about 71 GiB of expert weights after upload. The
  highest *sampled device-wide* CUDA use was 129,037,266,944 bytes on
  Lefty and 129,686,663,168 bytes on Righty, both in eager residency.
  The processes reached RSS high-water marks of 15,563,592 and
  15,854,436 KiB through decode. During eager fill, `nvidia-smi`
  attributed 85,375 MiB to each rank while `/proc/meminfo` showed 27.3 GB
  and 32.1 GB of cached file pages. Warm buffered reads are a large
  contributor to CUDA's apparent startup peak on these unified-memory
  hosts. The reference completed, so this does not establish the cause
  of the old serving run's termination.
- `P6_SLAB_DONTNEED=1` advises the kernel that complete pages from each
  successfully read eager expert tensor may be reclaimed. The hint is
  scoped to the source file and keeps partial pages shared by adjacent
  weights. It does not modify host settings or affect on-demand reads.
  The optimized server compiled. The focused Vyb fixture called libc
  successfully on Godzilla, skipped partial ranges, and detected an
  invalid descriptor for a complete page.

```sh
export TP_VYB_DIR=/srv/models/vybforge/toolchains/vyb-d78b0f69
export TP_VYB_SHA256=6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f
make -j2 -f native/Makefile VYB="$VYB" VYBDIR="$VYB_DIR" glm53-ptx
for mode in 0 1; do
  stamp=live-73470ee-ref-01
  if [ "$mode" = 1 ]; then stamp=live-slab-hint-01; fi
  P6_SLAB_DONTNEED="$mode" GATE_FULL=1 GX_DIR=/srv/models/glm53-checkpoint \
    P6_BF16_ATTN=1 P6_BFCACHE_GB=16 SKIP_MTP=1 VRAM_GB=82 \
    bash scripts/tp_pair.sh pair 45 2 "$stamp"
done
```

Compare peak observations and numerical captures, then run the device
candidate and its rollback gate against the saved reference before timing.

`artifacts/tp2/live-slab-hint-01` ran from
`b0365fe7fc64a3532bdc3053d6098ea4743bb1ae`. Both ranks passed the
native verifier with 138 tensors each and a maximum squared relative L2
error of zero. The numeric captures were byte-identical to the
reference. CUDA memory samples are device-wide observations.

| Sample | Lefty reference | Lefty hint | Righty reference | Righty hint |
| --- | ---: | ---: | ---: | ---: |
| After expert residency, bytes | 128303423488 | 113248092160 | 129427263488 | 102683066368 |
| Maximum sampled CUDA use, bytes | 129037266944 | 128181698560 | 129686663168 | 128047616000 |
| Process RSS high-water mark, KiB | 15563592 | 15703472 | 15854436 | 15805272 |

The hint reduced the after-residency reading by 14.0 GiB and 24.9 GiB.
Peak samples moved from eager residency to the end of prefill. Reduce
prefill cache pressure separately and keep a device baseline before
attributing any serving speedup. After the hint passed, Godzilla
started the one-row device gate with the previous toolchain pins.

```sh
export P6_SLAB_DONTNEED=1 GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16 SKIP_MTP=1 VRAM_GB=82
export P6_GPU_KDA=1 P6_KDA_PROJ_DEVICE=1 P6_KDA_OUTPUT_DEVICE=1 P6_KDA_GATE_DEVICE=1 P6_KDA_DECAY_DEVICE=1 P6_KDA_BETA_DEVICE=1
export P6_GPU_DSA_MLA=1 P6_DSA_PROJ_BUNDLE=1 P6_DSA_OUTPUT_DEVICE=1 P6_GPU_TARGET_HEAD=1
export P6_GPU_ROUTE=1 P6_GPU_ROUTE_FFN=1 P6_GPU_SHARED=1 P6_GPU_MOE_REUSE=1 P6_MOE_RESIDENT_META=1 P6_MOE_HC_CACHE=1 P6_TP_ASYNC=1
export P6_DEVFFN_LAYER=all P6_DFFN_TABLE_CACHE=1 P6_DFFN_GRAPH=1 P6_DFFN_GRAPH_ASYNC=1
GATE_FULL=1 bash scripts/tp_pair.sh pair 45 2 live-device-seq-01
VYBFORGE_GATE_REFERENCE="$PWD/artifacts/tp2/live-73470ee-ref-01" \
  VYBFORGE_GATE_CANDIDATE="$PWD/artifacts/tp2/live-device-seq-01" /tmp/vybforge-73470ee-glm-gate
```

### Repair KDA gated RMS and remove unused attention staging

`artifacts/tp2/live-device-seq-01` reached the KDA decode recurrence
on both ranks and stopped at layer 0 with `KDA_OUTPUT_DEVICE_FAIL`.
The old PTX emitted an eight-byte scale for each shared f64 index.
The kernel multiplied by eight again, so a 128-thread block addressed
up to 8,128 bytes into a 4,096-byte allocation. The corrected kernel
uses element indices. Rebuilt all required PTX modules and ran the
existing Vyb GPU regression with the pinned toolchain on both Sparks.
Each passed recurrence, tentative-bank isolation, rejection replay,
convolution preparation, and the two-row gated RMS comparison.

Warm DSA layers now reuse the absorbed matrices without unpacking a
new temporary f64 kv_b. The optional f64 cache retains only pointers
it owns and no longer reuses freed q_b, kv_b, or output allocations.
The server checks the absorbed-weight readback and both CUDA uploads.
KDA reads only the base and scale slots selected by that layer's
checkpoint layout. The arithmetic and projection shapes are unchanged.

```sh
# On each Spark, from /srv/models/vybforge after staging the rebuilt PTX.
tool=/srv/models/vybforge/toolchains/vyb-d78b0f69
VYB_STDLIB="$tool/stdlib" "$tool/build/vyb" --module-path native/kernels \
  --module-path native/tensor --module-path "$tool/bindings/cuda" native/host/test_kda_decode_gpu.vyb
# Then rerun the pinned one-row device command above with stamp live-device-seq-02.
```

### Keep streaming attention probes behind the profiling flag

The earlier profile guard skipped allocator and residual probes. The
KDA and DSA branches still formatted and wrote layer timing strings
on every emitted token. They now use the same `P6_LAYER_PROFILE`
setting. Teacher-forced runs and profile-enabled streaming retain
layer attribution. The default streaming path still records token
step timings, dispatch evidence, and error messages. A nonzero
post-attention exchange return now stops the request before the
next collective or token emission.

The pinned Vyb server built to an optimized object on Godzilla.
After the current gate, measure with identical serving settings and
`P6_LAYER_PROFILE=0` and `1` on the pair before attributing a speedup.

### Full one-row candidate executed but failed MoE parity

`artifacts/tp2/live-device-seq-02` ran from
`2b40510ee297d1f48e05ec32bba6a8891d54fce0`. Both ranks completed all
45 layers and both teacher-forced decode steps. KDA output, DSA output,
and routed FFN graph replay executed. The verifier rejected the first
MoE layer, layer 3 of decode step 0, on both ranks. Its squared relative
L2 error was `0.0025203194456168074`. Every prefill frame passed and
the layer 3 decode attention digest matched the reference. The warm
teacher-forced step was approximately 27.2 seconds. That is diagnostic
wall time and supplies no streaming throughput evidence.

Isolate router and shared-expert behavior with short two-rank probes.
These runs are for attribution. The release gate remains 45 layers.
Use the pinned toolchain exports above and the same checkpoint.

```sh
export P6_SLAB_DONTNEED=1 GX_DIR=/srv/models/glm53-checkpoint P6_BF16_ATTN=1 P6_BFCACHE_GB=16
export SKIP_MTP=1 VRAM_GB=2 SERVE_DUMP=0 IDX_REFRESH=0 MEM_TRACE=1
P6_GPU_ROUTE=0 P6_GPU_SHARED=0 bash scripts/tp_pair.sh pair 4 2 live-moe-split-ref-01
P6_GPU_ROUTE=1 P6_GPU_SHARED=0 bash scripts/tp_pair.sh pair 4 2 live-moe-split-route-01
P6_GPU_ROUTE=0 P6_GPU_SHARED=1 bash scripts/tp_pair.sh pair 4 2 live-moe-split-shared-01
```

Compare `l3s0attn` and `l3s0 s2` in both rank chains. Where the router
and shared paths agree, isolate the routed FFN and graph with host
routes and `P6_DEVFFN_LAYER=shadow:3` before enabling the combined path.

### Restore the reference router inputs on device

The short probes showed identical attention and shared-expert output.
GPU routing alone replaced three of the first MoE layer's eight
selected experts. A temporary Vyb diagnostic compared the new direct
BF16-weight FP64 accumulation with the existing unpacked FP64 GEMM.
All 288 logits were identical on both ranks. The correction bias was
corrupted when the device router parsed a borrowed String. Its first
value changed between ranks, and most entries read as zero. The host
reference read the same checkpoint entry correctly at its owner.

Parse the bias where the checkpoint read is owned, then pass the
numeric vector to the device uploader. Keep the packed router
weights on the GPU and preserve the reference's left-to-right FP64
projection. The optional shared-expert path casts the same resident
activation when the router used FP64. The split-K FP32 experiment
remains opt-in through the existing `VYBFORGE_MMBF16` setting.

Both Sparks passed `native/host/test_glm_route_gpu.vyb` with
`--module-path native/kernels`, `--module-path native/tensor`, and
pinned CUDA bindings. The new fixture covers FP32 cancellation, the
BF16 checkpoint layout, and both rows. In the same four-layer setup
as above, `live-moe-bias-route-01` matched the reference's layer 3
attention and residual digests across both decode steps on both
ranks. `live-moe-bias-graph-01` did as well with `P6_GPU_ROUTE=1`,
`P6_GPU_SHARED=1`, `P6_GPU_ROUTE_FFN=1`, `P6_DEVFFN_LAYER=3`,
`P6_TP_ASYNC=1`, `P6_DFFN_GRAPH=1`, and `P6_DFFN_GRAPH_ASYNC=1`.
Repeat the full one-row command above as `live-device-seq-03` to
verify all model layers and the activation reuse option.

### Remove duplicate FFN staging from DSA attention

The DSA attention branch still resolved and staged FFN tensors from
its old inline MoE implementation. Its `moe_tail_step` call loads the
same tensors under its own cache. In particular, attention allocated a
3,145,728-byte unpacked FFN mixing matrix on each DSA layer each pass
and never freed it. Dropping that work removes 33 MiB of allocated
bytes per rank per 45-layer decode pass. It also removes the unused
DSA-specific copy of the FFN norm, router weights, and bias. The dense
FFN's already resident mixing weights no longer trigger a file read
on warm steps. The teacher-forced completion line now reports actual
layer and pass counts, including short diagnostic runs.

Godzilla emitted the optimized Vyb object. Live verification will
compare full two-row and rollback captures against the sequential
reference. These changes do not by themselves establish memory
stability during streaming.

### Optimized one-row decode passes on Lefty and Righty

`artifacts/tp2/live-device-seq-03` ran the one-row recipe above from
`b4ee4ed8b92181304b61198e1d6d9c6f0681435d`. It passed the native
verifier against `live-73470ee-ref-01` for all 138 tensors on each
rank. The maximum squared relative L2 error was
`1.3444203532100376e-13` on Lefty and `2.0990585794965451e-13` on
Righty. The rank logs show device attention and vocabulary projection,
resident routed experts, shared-activation reuse, and FFN graph replay.
The second teacher-forced decode pass took 26,288 ms and 26,379 ms.
The Lefty log attributes most of its wall time to legacy diagnostics
in the decode prologue. Use caller-timed streaming for throughput.

The two-row and rollback runs use the same one-row settings except
for the flags below. They stage the duplicate-FFN memory fix
`5db9790` and disable the high-volume digest diagnostics. Full numeric
captures and dispatch gates remain enabled.

```sh
export DIGEST=0 DECODE_R=2 P6_KDA_PAIR_PROJ=1 P6_DSA_PAIR_MLA=1
GATE_FULL=1 bash scripts/tp_pair.sh pair 45 2 live-device-batch-01
GATE_FULL=1 GATE_ROLLBACK=1 bash scripts/tp_pair.sh pair 45 2 live-device-rollback-01
for stamp in live-device-batch-01 live-device-rollback-01; do
  VYBFORGE_GATE_REFERENCE="$PWD/artifacts/tp2/live-73470ee-ref-01" \
    VYBFORGE_GATE_CANDIDATE="$PWD/artifacts/tp2/$stamp" /tmp/vybforge-73470ee-glm-gate
done
```

### Full two-row numerical capture passes

`artifacts/tp2/live-device-batch-01` captured both causal output rows
from `5db979048ae24b18f4c9a1fc8d4546cf8210e0af` on both ranks. The
standalone Vyb verifier accepted all 138 tensors per rank against the
sequential reference. The maximum squared relative L2 errors were
`1.3444203532100376e-13` on Lefty and `2.0990585794965451e-13` on
Righty. Both ranks executed paired KDA projections and paired DSA MLA.

The launcher returned failure because it required three warm-cache
reuse markers after the single batched pass. It now requires those
markers for rollback, sequential, and serving requests. The single-pass
batch capture still checks numerical artifacts, completion, and the
requested device dispatches. Replaying both real rank logs against the
launcher accepted the single-pass case and rejected the rollback case
with each missing warm-cache marker on both ranks.

`live-device-rollback-01` runs the two-row rejection and one-row replay
against the same native sequential reference before streaming.

### First streaming code result and benchmark overhead

The full rollback capture in `artifacts/tp2/live-device-rollback-01`
passed both ranks at the same error as the pair capture. It rejected
1920 and replayed 1919. The last teacher-forced pass, with digests
already disabled, took 2,122 ms on Lefty and 2,141 ms on Righty.

`live-code-greedy-01` used commit `7d1f8aaa493f789c9e155ba2be4f19ed3845578c`,
72 GiB expert slabs, and the one-row optimized settings above. Both
ranks completed, but emitted only nine tokens. The client correctly
rejected the sample. Its raw trace gives TTFT 230,480 ms and 0.2358
emitted tokens/s over the final four gaps, below the required measurement
length. The tokens decode to `</think>I can't assist with that request.`
`live-code-reference-head-01` used the same settings with
`P6_GPU_TARGET_HEAD=0` and emitted the identical nine IDs. Both prompt
fixtures were independently decoded against the pinned vocabulary and
matched the rendered checkpoint chat template exactly (60 and 82 IDs).

The code profile attributes about 2.0 s per late pass on Lefty to the
routed collective span, with much of it waiting for Righty. The rank
wrapper also enabled Vyb's String registry scans and prefix histogram
by passing empty environment variables. The default launch now unsets
those values. Explicit diagnostic settings still pass through. The
prefill digest scans, DSA index formatting, and historical trace-file
writes are behind `P6_LAYER_PROFILE=1` in serving. These changes do
not affect captured layer values or EOS. The server compiled on
Godzilla. The Vyb digest and shell environment fixtures passed.

Keep the original prompts and EOS handling. The existing TensorFold
container's EXL3 snapshot matches the four pinned metadata hashes.
Compare the fixed prompts with that independent engine before changing
model arithmetic. Retain tokens and raw caller timing even when a
run ends earlier than the release benchmark requires.

### Independent checkpoint control

`artifacts/tp2/live-tensorfold-reference-01` contains both request and
response files from the existing TensorFold v0.6.0 reference pair. The
snapshot's config, index, tokenizer and chat-template SHA-256 values
match the hashes above. The requests used the frozen code and math
texts, one stream, `temperature=0`, `top_p=1`, and `max_tokens=160`.
TensorFold reported the expected 60 and 82 prompt tokens and returned
160 reasoning tokens for each workload with `finish_reason=length`.
The code response began reasoning about the interval tree. Native Vyb
instead emitted the closing think token first with either vocabulary
projection. A native-vs-native numerical gate cannot detect this
shared forward-path discrepancy. Compare the same full prompt at
prefill layer boundaries to locate the first divergence.

`live-math-greedy-01` stages the opt-in diagnostics change `f930f95`
with the same one-row settings as the code baseline and switches
`BENCH_WORKLOAD=math`. It is the first native math streaming probe.

### First complete native math sample and code prefill capture

The math run emitted 160 tokens, with 144 in the measured window.
No speculative drafting was enabled. The Vyb client recorded
0.294344 tokens/s, 254,050 ms to first token, 2,875 ms p50 and
4,418 ms p95 between emissions. Both ranks finished. The highest
sampled device use was 127,122,178,048 bytes on Lefty and
127,829,049,344 bytes on Righty, both after prefill. The process RSS
high-water marks were 21,375,632 and 22,271,104 KiB, respectively.
These are a single baseline trial and device-wide CUDA samples.
The reference returned 160 tokens on both workloads and reported
3.3105 s and 3.7228 s of internal decode time for code and math,
respectively. Its timing excludes caller-side token arrival.

The same code prompt was replayed with `PREFILL_TRACE=1` at
`live-code-prefill-trace-01`. It emitted the same nine IDs, and the
benchmark rejected the short sample again. Both ranks captured 46
finite last-token residual matrices, including the input embedding.
The capture headers confirm all 60 frozen input IDs. On each rank,
the relative L2 difference between the native and independent CPU
results after layers 0, 1 and 2 was 1.615e-6, 1.576e-6 and 1.705e-6.
Layer 3 attention agrees to 1.969e-6 on the recorded squared-norm
checksum. This attention comparison uses the full prompt checksum.

The CPU MoE oracle had assumed the trellis and both scaling tensors
shared a shard. Layer 3 expert 94's gate projection disproved that
assumption. The trellis is in shard 4 and both scaling tensors are
in shard 3. The oracle now resolves each component through the index.

The full Vyb server compiled on Godzilla and executed the trace
on both Sparks. Godzilla's project checkout holds the recorded
launch settings, raw rank logs, benchmark receipts, and captures in
`artifacts/tp2/native-diagnostics-20261201`. From the isolated
worktree, run the exact diagnostic command with the archived settings.

```sh
bash "$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201/vybforge-live-code-prefill-trace-01.sh" trace
```

Initial math timings show different bottlenecks across the run.
For the 20–29 decode step window, the median sum of routed NCCL spans
per step was about 1,030 ms on Lefty and 162 ms on Righty. Late in
the same trial, both ranks reported about 132 ms while the MoE
prelude itself consumed more time. These spans include peer waits.
Gate the packed FP64 MoE projection separately before using it in
a serving comparison.

### Restore routed experts to native prefill

The independent EXL3 calculation completed layer 3. At the last
prompt token, both ranks had a relative L2 error of 0.752928 after
the layer's FFN. All earlier captured layer boundaries were within
1.705e-6 and the layer 3 attention checksum agreed. The ranks'
46 captured matrices were bit-identical. Applying the checkpoint's
final norm and vocabulary weights to the native layer 44 matrix
on the CPU also selected token 154842 (`</think>`), with a logit of
12.302. The leading text token from the TensorFold reasoning was
785 (`The`), whose logit on the native residual was 9.254.

The old rank launcher set `P6_FUSED_GATE=0` while the prefill engine
defaulted to `P6_FUSED_ONLY=1`. As a result neither packed projection
nor dequantized fallback filled the gate, up or down vectors. The
expert iteration, shared expert and cross-rank combine still ran.
The first native code and math samples and the existing numerical
fixtures used that combination. They diagnose the old path but
cannot qualify a corrected engine.

The launch now selects the packed projection by default. Turning it
off selects the dequantized fallback. Explicit comparison mode
retains the fallback and runs both projections. Prefill checks every
expert output length before activation and scatter, and the rank
runner forwards the effective prefill options. Compare the repaired
code trace with the CPU layer 3 oracle, then recapture the full eager
and optimized gates with routed prefill enabled before timing either
workload for release.

The repaired code trace was staged from `be90fdd`. Both ranks
reported `fused_gate=1`. At the same frozen prompt and checkpoint,
the native residual after layer 3 had a relative L2 error of
0.000243057 and a maximum absolute error of 0.000105753 versus
the CPU calculation on each rank. The two ranks matched exactly.
The earlier error of 0.752928 was from the configuration that
dropped the routed experts. Godzilla retained the early traces
and `layer03-verify.log` in the repaired run's diagnostics directory.

The optional packed FP64 hyperconnection projection passed the
older fixture as a decode-only experiment on both ranks. The
Vyb verifier reported 138 tensors per rank and maximum squared
relative L2 errors of 1.344e-13 and 2.099e-13. That fixture used
the old prefill configuration.

The updated packed experiment is at `2addaca` in the isolated
Godzilla worktree `/tmp/vybforge-routed-hc-packed`. It starts from
the routed prefill fix. Each warp computes a coefficient from the
packed BF16 weights and normalizes the input in FP64. This removes
the temporary unpacked matrix and the host RMS pass while preserving
the reference scaling. The Vyb server and GPU test driver compiled.
Both Sparks assembled the PTX for SM 12.1 with 34 registers and no
spills for the new kernel. Compare a fresh eager capture with the
new packed path before using it for serving measurements.

The repaired full code trial emitted 160 tokens and measured
144 after warmup. It took 322,034 ms to first token, with 4,058 ms
p50 and 4,087 ms p95 emission latency, for 0.246475 tokens/s.
The first 22 emitted IDs match the tokenized TensorFold reasoning
prefix. The maximum sampled device-wide use during prefill was
129,648,467,968 bytes on Lefty and 129,703,374,848 on Righty.
Process RSS high-water marks were 22,487,100 and 22,369,260 KiB.
The raw receipt, timing, and both rank logs are archived under
`native-diagnostics-20261201/live-code-prefill-repaired-01`.
This is one greedy code trial. The repaired math trial, repeated
runs, and speculative parity are still open.

The follow-up GPU preparation experiment at `112a6aa` moves
hyperconnection collapse, Sinkhorn normalization, and the FFN
input RMS into a second Vyb kernel. It compiled on Godzilla and
assembled without spills on both Sparks. The benchmark still
uses the host prepare path at `be90fdd`. The new kernel will enter
the full numerical gate after the repaired eager reference.

### Keep Vyb vector reclamation enabled by default

The pinned compiler at `d78b0f69` checks the presence of
`VYB_NORECLAIM` when compiling cleanup for owned vectors bound
inside match arms. The rank launcher passed an empty value, which
disabled that cleanup. The launcher now unsets an empty value and
preserves explicit overrides. The shell fixture reached the
pinned-compiler invocation with the variable absent for both the
unset and empty inputs, and with value `1` for the explicit input.
Use another run on both ranks to measure memory behavior.

The compact EXL3 experiment at `d4a912a` in the isolated Godzilla
worktree `/tmp/vybforge-routed-exl3-compact` stages a matrix tile
once and accumulates 64 input rows per block, compared with eight
in the current routed kernel. It writes one eighth as many split
partials and changes only the grouping of the FP32 sum. The
server compiled on Godzilla and both Sparks assembled the Vyb
kernel for SM 12.1 with 39 registers and no spills. The full
numerical comparison and serving timings are pending.

### Full numerical gate for GPU MoE preparation

The eager run `live-routed-eager-gate-01` and GPU run
`live-routed-hc-prepare-gate-01` both completed 45 layers and two
teacher-forced decode passes on Lefty and Righty with routed
prefill enabled. The Vyb numerical verifier checked all 138
tensors on each rank against that eager reference. The maximum
squared relative L2 error was 1.620e-13 on Lefty and 3.311e-13 on
Righty. A clean rebuild of the verifier reproduced the comparison.
The tested GPU path is available with both `P6_MOE_HC_PACKED=1`
and `P6_MOE_HC_DEVICE_PREP=1`. The gate compares model tensors.
It does not measure emitted-token throughput.

The repaired code trial gives a warm latency breakdown across decode
steps 80 to 149. The median rank wall time was 4,046 ms per step.
Summed MoE windows accounted for 1,032 ms on Lefty and 1,036 ms on
Righty. About 675 ms of that was the MoE prelude. Routed collective
spans accounted for 124 ms and 128 ms, including peer waits. Time
outside the reported MoE windows remains the larger share. The
separate attention metadata experiment at `3083778` caches immutable
coefficients and replaces element-wise weight copies with bulk
slices. It compiled and awaits a live numerical gate.

The compact EXL3 run completed both teacher-forced passes on both
ranks and logged the 64-row dispatch. Against the same repaired
eager reference, all 138 tensors passed on each rank. The maximum
squared relative L2 error was 1.3804e-11 on both ranks. Enable it
with `P6_DFFN_COMPACT_TILE=1` on the resident routed-expert path.
The raw gate captures and verifier result are archived in
`native-diagnostics-20261201/live-routed-exl3-compact-gate-01`.

A clean checkout of `7268042` built the server object, GLM PTX,
benchmark client, and numerical verifier. The rebuilt benchmark
client recomputed the 0.246475 tokens/s code result from the raw
receipt and reported that the three-trial requirement was open.
The same checkout is pinned for the corrected math trial and the
code speculative parity run. The separate attention experiment at
`575e9d9` applies residuals on the GPU using the Vyb MoE residual
kernel. It compiled and assembled on both Sparks. Its live gate
is pending.

### Corrected math streaming baseline

The clean `7268042` checkout ran `live-math-routed-reclaim-01`
with vector reclamation enabled and the packed routed prefill fix.
Both ranks finished all 160 tokens. The Vyb client measured
0.272130 emitted tokens/s across 144 tokens, with 298,457 ms to
first token, 4,187 ms p50 and 4,246 ms p95 decode latency.
The first five IDs match the tokenized TensorFold reasoning prefix.
Both engines reason about the pinned lattice-path prompt.

The highest sampled device-wide memory was 129,694,285,824 bytes
on Lefty and 129,722,920,960 on Righty during prefill. RSS high-water
marks were 22,550,732 and 22,348,800 KiB. In a 30-second sample of
early decode, median GPU utilization was 27% and 38%, respectively.
The code and math trials use different prompts. These observations
do not isolate the effect of the allocator change.

Godzilla retains the raw receipt, rank logs, and GPU samples in
`artifacts/tp2/native-diagnostics-20261201/live-math-routed-reclaim-01`.
The archived launch script selects the clean worktree explicitly.
The current queue uses that checkout for native prompt-lookup
speculation on code, then verifies the two combined GPU changes
from clean `51c2e0b` before attempting the combined streaming run.

### Further Vyb experiments compiled on Godzilla

- `6a9327c` reuses the packed expert slab in prefill and retains the
  existing cold fallback for a missing tensor.
- `c41a3a5` computes router dots with coalesced warp reads and a fixed
  FP64 reduction. The Vyb regression driver compiled and the revised
  kernel assembled on both Sparks.
- `b57a263` skips DSA index scoring when the prefix fits entirely
  within the frozen index limit. The revised MLA kernel assembled
  on both Sparks.
- `157166a` borrows resolved tensor locations in hot decode lookups
  while preserving the owned lookup entry points.

These isolated changes still require live comparisons.

### Code speculative parity and decode metadata

The clean `7268042` checkout ran `live-code-routed-spec-01` on Lefty
and Righty. Both ranks reported 15 draft attempts, eight accepted
tokens, and 160 emitted tokens. The Vyb receipt verifier reported
`BENCH_PARITY_OK workload=code tokens=160` against repaired greedy
code. The speculative run measured 0.265586 emitted tokens/s across
144 measured tokens, with 276,635 ms to first token, 4,035 ms p50
and 4,368 ms p95 decode latency. This is one run. Math parity is
still open. The largest reported device-wide samples were
129,622,454,272 bytes on Lefty and 129,665,728,512 on Righty.
Host RSS high-water marks were 22,373,912 and 22,374,640 KiB.

The archived receipt, rank logs, launcher and full verifier output
are under `native-diagnostics-20261201/live-code-routed-spec-01`.
From the repository root, the exact launcher and comparison can be
replayed through the archived `vybforge-live-code-spec-followup.sh`
on Godzilla. It launches the source pinned above and uses the same
benchmark client to check the emitted IDs.

Two native Vyb cache-hit trials on Godzilla passed an owned 40-entry
`GxLoc` to a lookup 50,000 times. They took 35,232 and 38,817 ms.
The borrowed signature took 15 ms in both runs with identical
results and no checkpoint reads. This isolates Vyb copy overhead.
Candidate `157166a` changes hot attention and FFN lookups, and
`17db591` borrows MoE metadata and retains the owned API wrappers.
The combined candidate built successfully. The queue first runs the
combined device preparation and compact EXL3 correctness gate and
code trial, then repeats the corresponding checks with the borrow
candidate. The MTP layout smoke is queued after those runs. The native
microbenchmark, compiler log and candidate launchers are archived
under `native-diagnostics-20261201/metadata-borrow`.

### Combined GPU rollback gate and next runs

Clean `51c2e0b` passed the 45-layer rollback gate with packed GPU
MoE preparation and compact EXL3 enabled together. Both ranks
dispatched the paired KDA, paired DSA, and 64-row EXL3 paths. Each
rejected token 1920, replayed token 1919 and passed all 138 Vyb
numerical comparisons against the corrected eager capture. Squared
relative L2 peaked at 1.3804e-11 on both ranks. The raw captures,
rank logs, verifier output and exact launcher are archived under
`native-diagnostics-20261201/live-combined-rollback-01`.

The same settings are scheduled for a full greedy code trial on
`51c2e0b`, then for the Vyb checkpoint metadata borrow candidate.
After the MTP layout smoke, clean `7268042` is queued for the
160-token math speculative run and Vyb receipt comparison against
`live-math-routed-reclaim-01`. The launcher and follow-up command
are archived in `native-diagnostics-20261201/math-speculation`.

Candidate `3a62d14` applies the existing Vyb GPU preparation kernel
to KDA input normalization and hyperconnections under
`P6_KDA_HC_DEVICE_PREP=1`. It uses separate attention and FFN
parameter slots. The server built on Godzilla and the shared Vyb
kernel assembled for SM121 on both Sparks. The candidate still
copies the prepared KDA input and residual coefficients to the
host for downstream consumers. The candidate gate is queued after
math parity. Its exact source and launcher are archived under
`native-diagnostics-20261201/kda-hc-prep`.

### Combined code throughput and rank timing

Clean `51c2e0b` completed `live-combined-code-01` with
`P6_MOE_HC_PACKED=1 P6_MOE_HC_DEVICE_PREP=1 P6_DFFN_COMPACT_TILE=1`.
The Vyb client measured 0.296022 emitted tokens/s over 144 measured
tokens, with 269,198 ms TTFT, 3,802 ms p50 and 3,853 ms p95. The
combined greedy trial emitted the same 160 token IDs as repaired
greedy code. The increase from 0.246475 tokens/s is 20.1%. Both
are single trials.

The largest reported device-wide samples were 129,586,356,224 bytes
on Lefty and 129,577,275,392 on Righty. Host RSS high-water marks
were 22,462,344 and 22,472,024 KiB. The raw rank logs, client receipt,
GPU utilization samples, source SHA and launcher are in
`native-diagnostics-20261201/live-combined-code-01`.

Median rank decode wall time rose from 2,805/2,804 ms in steps 20–78
to 3,829/3,823 ms in steps 79–158. Lefty spent most of the difference
in the reported MoE combine window, which includes peer waits. A
30-second sample before the change measured median GPU utilization
of 20.5% on Lefty and 24% on Righty. The phase timing candidate
`0c6efae` adds opt-in decode timing with `P6_LAYER_TIMES=1`.
It built on Godzilla. The launcher and patch are archived under
`native-diagnostics-20261201/decode-phase-times`.

On `codex/spark-tp2-kda-resident`, `68bf08c` passes the prepared
KDA input to projection in device memory when Q/K/V, beta, decay
and gate projection all use the GPU. `af29045` adds
`P6_KDA_GRAPH=1` for Vyb recurrence graph replay, with a fixed
graph for each slot and state-bank transition. Both revisions built.
Their numerical gates are queued. The CPU HC fallback borrow
experiment `9aae251` matched the scalar reference on all 1-, 2-,
4-, and 20-row cases. Its one-row timing runs overlapped the owned
timing runs. It stays out of the throughput candidate.

On `codex/spark-tp2-mtp-draft`, `dc3dce9` builds an opt-in
checkpoint MTP proposal by pairing each committed target state with
the next known token. It extends the MTP cache through committed
target rows and uses the shared sharded vocabulary head. The short
Vyb smoke client requires 12 complete streamed IDs and checks them
against the repaired greedy prefix. It accepted an identical fixture
and rejected a changed token at index 5 on Godzilla. Live execution
is queued after the legacy MTP layout smoke. The throughput verifier
continues to require the full measured window and three trials.

### Metadata borrowing gate and decode memory

Both ranks completed two teacher-forced passes through 45 layers at
`17db591`. The Vyb checker passed all 138 tensors per rank against
the repaired eager capture. The maximum squared relative L2 error
was 1.3804e-11 on each rank. Raw captures, launch commands and
verifier output are in
`native-diagnostics-20261201/live-metadata-borrow-gate-01`. The
matched 160-token code benchmark uses the same candidate and flags.

Memory tracing now samples at every 16 generated tokens during
streaming, supplementing the startup, prefill and end-of-decode
samples. This gives a time series for checking stability after the
caches warm. It built on Godzilla. The running timing comparison
remains pinned to its original source and flags.

Candidate `0b16a30` on `codex/spark-tp2-moe-resident` keeps the
prepared input and residual coefficients on the GPU through routing,
the shared expert and TP combine. The host build passed. A numerical
gate and a conditional matched serving run are queued after phase
timing. They require the metadata borrow gate to pass first. Exact
commands and compiler output are in
`native-diagnostics-20261201/moe-resident-combined`.

### Metadata borrowing throughput

Clean candidate `17db591` completed the matched greedy code trial.
All 160 emitted IDs matched the combined baseline at `51c2e0b`.
The Vyb client measured 0.601609 tokens/s across 144 tokens, up from
0.296022 tokens/s with those settings. TTFT was 261,105 ms, p50 was
1,671 ms and p95 was 1,712 ms. Each configuration has one trial.

Median wall time on Lefty was 1,660 ms for steps 20–78 and 1,663 ms
for steps 79–158. Righty measured 1,661 ms and 1,663.5 ms. The step
79 slowdown in the prior trial did not recur. Peak reported
device-wide samples were 129,638,895,616 bytes on Lefty and
129,518,161,920 on Righty. Host RSS high-water marks were 21,821,852
and 22,336,716 KiB. The receipt, rank logs and exact launcher are in
`native-diagnostics-20261201/live-metadata-borrow-code-01`.

The borrowing fixes are now on the feature branch. The timed source
is `17db591`. The feature branch also contains periodic memory
sampling, which was outside this matched timing comparison.

## Operation Home Run

The release objective is now 100 sustained accepted output tokens/s
from one interactive stream on Lefty and Righty together. Count
complete tokens delivered to the caller, including draft, verification,
communication and synchronization in elapsed time. Keep the pinned
short code and reasoning workloads, three trials per workload
and 128 measured outputs per trial after 16 warmup tokens. Retain
the 45-layer numerical gate and exact greedy parity for greedy
speculation. Characterize longer representative contexts independently
and report aggregate serving throughput separately. The current
native serving geometry caps prompt length at 256, so extending that
limit is work for the longer-context gate.

### Hardware envelope, first pass

Both live Sparks report GB10, Linux `6.17.0-1014-nvidia`, driver
`580.142`, CUDA compiler `13.0.88`, and installed NCCL package
`2.31.2-1+cuda13.4`. The direct interface reports a 200,000 Mb/s
link and active RoCE on both machines. Twenty ICMP echoes each
way on the direct network gave mean round trips of 0.365 ms from
Lefty and 0.370 ms from Righty, with zero loss. These are IP
round trips. NCCL and RDMA transport timing need separate samples.

The published NVIDIA release lists a newer 580 driver, CUDA
13.0.3, and Linux 7.0. NVIDIA also documents a previous multi-Spark
performance regression and fixes for unified-memory pressure.
These are comparison configurations and hypotheses for a controlled
stack experiment. The timing control remains pinned to the
live stack until the baseline is measured.
[NVIDIA DGX Spark release notes](https://docs.nvidia.com/dgx/dgx-spark/release-notes.html)

The Vyb envelope probe built on Godzilla and its PTX assembled for
SM121 on both Sparks. It measures 256 MiB pinned host/device and
device/device copies, batch launch, empty synchronization, and
launch with synchronization. Payload copy bandwidth is one count
of each transferred byte. Device/device copies perform a read and a
write, so report payload and traffic estimates distinctly. The next
idle slot precedes math parity and adds three native NCCL trials
each for 32 KiB, 1 MiB and 16 MiB. Raw probes, exact launchers
and ICMP captures are under
`native-diagnostics-20261201/home-run-envelope`.

The latest native run remains 0.601609 tokens/s on code, with
1,660–1,664 ms median wall time per rank over the steady decode
windows. The rank counter reports 0.011755061248 BF16 TFLOP
per target step. With one row and one BF16 weight per multiply-add,
that corresponds to about 11.76 GB of nominal BF16 operands per
rank before cache reuse. Hardware traffic needs measurement, as
do routed EXL3 bytes, shared weights, metadata, cache accesses
and duplicated rank reads. Measure those terms and the amortized
traffic for accepted speculative outputs before drawing a roofline.

The covered-prefix DSA candidate `616ae05` leaves query and latent
projection results on the GPU through causal MLA. The BF16 candidates
`819b3fd` batch parameter uploads and `98602f0` read contiguous
checkpoint weight rows across warps. Native host builds passed.
The warp and DSA PTX assembled on both Sparks. Preserve the
separate correctness and timing comparisons for those variants.

The safetensors header inventory fixes the active top-eight routed
expert payload at 4,240,248,768 bytes per target row across both
ranks when each expert is loaded once. All 288 experts in each
routed layer have equal payload size. Additional logical checkpoint
bytes are 9,366,356,992 for KDA, 2,583,736,320 for DSA projections,
164,381,184 for DSA indexers, 2,113,929,216 for shared experts,
and 1,268,776,960 for the sharded output head. These figures
describe tensors. Cache hits, layout transforms and rereads change
memory controller traffic. The 34 KDA states occupy 285,212,672
bytes on each rank and the unique DSA latent payload adds 45,056
bytes per cached context row per rank.

The rank probes captured the same ConnectX firmware `28.45.4028`
and different BIOS versions. Lefty reports `GX10DGX.0105` and
Righty `GX10DGX.0106`. Preserve these labels in the run logs when
comparing either rank. No stack change has been made.

Enable `P6_ROUTE_TRAFFIC=1` to sample target passes 16–23. The
Vyb engine reads the selected IDs on the diagnostic path and counts
owned trellis and scale bytes, unique experts, issued target rows,
and committed rows. This accounts for repeated choices within a
verification window. Use ordinary benchmark flags for throughput.
Archive the trace alongside the header inventory and hardware
tests, then combine measured time, weight reuse and acceptance
into the decode roofline.

The native report verifier now requires 100 accepted tokens/s on
each workload. Synthetic receipts at exactly 100 passed for both
workloads and receipts at 90.9091 failed for both. These fixtures
exercise the release predicate. They are not hardware results.

### MTP layout and diagnostic memory

The legacy `live-routed-mtp-layout-01` run staged all 25 draft
tensors, processed the full 45-layer chain and emitted draft ID 685
at logit 13.1922 on both ranks. The launcher was interrupted during
collection in response to high host memory. The original rank logs
were recovered and both recorded `CHAIN_OK` for both passes. The
layout smoke does not exercise acceptance by the native verifier.

Peak RSS was 92,129,064 KiB on Lefty and 92,175,256 KiB on Righty.
At final MTP output the old code built a single 154,880-element
text line by repeated string concatenation. The fix streams the
same format in bounded chunks into the configured chain file and
checks each write. A Godzilla probe preserved all 154,880 values
and their order. The write took 213 ms and the whole probe process,
including JIT, peaked at 131,504 KiB. A fresh native serving object
also built. Live memory validation for the patched dump is open.

The first hardware reservation saw the preceding CUDA context
during teardown and released the pair to the queued math
speculative trial. The next reservation waits for both devices
to become idle after math. It runs the Vyb streaming, copy and
launch probes, host-buffer RoCE controls, NCCL collectives and
the existing EXL3 harness before resuming the KDA queue. The
launchers and the MTP failure snapshots are in
`native-diagnostics-20261201/home-run-envelope`.

### Longer contexts, DSA checkpoint dtype and collective join

The warmed metadata-borrow teacher-forced pass attributed roughly
0.54 s per rank to 11 DSA layers. Its early mix window spent about
38 ms per layer before the absorbed-weight reuse. This diagnostic
run enables the gate instrumentation and gives phase priorities.
Serving timings remain sourced from the actual benchmark receipts.

The pinned EXL3 checkpoint stores every indexer pool compression
offset tensor as BF16 with shape [4, 128]. The main prefill and
decode paths previously read those raw bytes with the FP32 reader.
Commit `a87d24a` selects the decoder from the checkpoint dtype and
caches decoded offsets per layer. An independent bitwise decode
matched all 5,632 values from all 11 checkpoint DSA layers exactly.
The Vyb probe also rejected the wrong dtype and mismatched length.
The server compiled. Full paired numerical and output checks are
queued. This is a correctness repair for index selection, and the
pinned short workloads fit within the configured DSA selection limit.

The frozen benchmark now supports `code-context` at 185 input
tokens and `math-context` at 202. Both were encoded with the pinned
checkpoint tokenizer and independently matched by the native Vyb
encoder. The benchmark client records input length in each new
receipt. A loopback fixture verified the request and receipt at
185 input tokens and 160 output events. The default report still
checks the original code and math suites. Set
`VYBFORGE_BENCH_REPORT_WORKLOAD` to report a single frozen workload.
The extended-context live launchers are archived under
`native-diagnostics-20261201/home-run-contexts`.

Use `P6_SPEC_PROFILE=1` to record issued rows, committed rows,
emitted tokens and phase times per speculative target pass. This
is the acceptance-distribution diagnostic. The caller-side benchmark
remains the source of end-to-end accepted throughput.

The new MoE candidate `664fe1d` uses a CUDA completion event to
order the residual combine after routed NCCL reduction. The host
stages the combine parameters before enqueuing the stream
dependency. The candidate compiled and is queued behind the
resident-MoE gate. It moves an ordering dependency onto the
device, while the current residual readback continues to wait for
completion. A matched live comparison is needed for any speed claim.

### Paired physical probes and speculative acceptance

Both Sparks sustained 226.051 GB/s on the Vyb streaming-read
probe and copied 110.127 GB/s of device-to-device payload. The
pinned host-device copy rate was 58.435 GB/s on Lefty and
58.835 GB/s on Righty. Batched launches averaged 2.15 and 2.05 µs.
Launch plus synchronization took 4.95 µs on both. The direct
RoCE host-buffer controls measured 1.49 µs median for a 64-byte
send and 109.26 Gbit/s median for 1 MiB one-way writes.

The Vyb NCCL controls ran in lockstep on both ranks for all nine
trials. Median per-call means for 32 KiB were 42.5 µs on Lefty and
45 µs on Righty. The means for 1 MiB and 16 MiB were 641.7 and
950 µs on both. These are isolated host-observed controls.
The initial synthetic EXL3 comparison exited before timing
because its module path omitted the Vyb kernel directory.
The retry adds that path.

With the current replicated tensors and an even routed split,
reading 18.060 GB once per rank at 226.051 GB/s takes 79.891 ms.
This scenario yields 12.52 passes/s and requires about eight
accepted outputs per pass for 100 tokens/s before compute and
communication. Cache reuse, the actual routed split and rank
sharding can change this estimate.

For the short math prompt, the paired native two-row suffix
speculator emitted the same 160 IDs as its paired greedy control.
It accepted 49 of 54 drafts, used 110 target passes for the 159
post-prefill outputs and measured 0.417018 accepted tokens/s over
144 outputs. TTFT was 299077 ms. Median and p95 decode latency
were 3206 and 4287 ms. Peak RSS was 22604380 and 21571192 KiB
on Lefty and Righty. The short code result on the metadata-borrow
engine remains 0.601609 tokens/s from one greedy run. The two
receipts use different commits and experimental modes.

The native Vyb trace replayer uses each greedy prefix available at
draft time. It reads target IDs only as far as the first mismatch
in a verification window. Width two reproduced the live counts
of 15 issued and 8 accepted on code and 54 issued and 49 accepted
on math. Outputs per pass across both frozen 160-ID receipts:

| Maximum target rows | Code | Math |
| --- | ---: | ---: |
| 1 | 1.000 | 1.000 |
| 2 | 1.053 | 1.445 |
| 4 | 1.082 | 1.828 |
| 8 | 1.097 | 2.065 |
| 12 | 1.097 | 2.208 |

This test measures acceptance from fixed full-run traces. The GPU
serving window still supports two rows. Prioritize measuring the
native MTP drafter and reducing replicated target reads before
widening suffix lookup in production.

From the feature checkout on Godzilla, replay the archived code
and math receipts with the pinned compiler:

```bash
v=/tmp/vyb-multiline-borrow/build/vyb-short-circuit
base=$HOME/Projects/VybForge/artifacts/tp2/native-diagnostics-20261201
for workload in code math; do
    receipt=$base/live-metadata-borrow-code-01/bench.json
    if [[ $workload == math ]]; then
        receipt=$base/live-math-routed-reclaim-01/bench.json
    fi
    VYBFORGE_REPLAY_WORKLOAD=$workload VYBFORGE_REPLAY_GREEDY=$receipt \
        "$v" --module-path native/glm53 --module-path native/tokenizer \
        --module-path native/json native/host/glm_spec_replay.vyb
done
"$v" --module-path native/glm53 native/host/test_glm_speculative.vyb
```

Probe commands and raw logs are under
`native-diagnostics-20261201/home-run-envelope`. The paired math
receipt, memory samples and parity proof are under
`native-diagnostics-20261201/live-math-routed-spec-01`.

## Separate device-resident decode path

The device path lives on `codex/spark-device-decode`. The existing
serving loop supplies the numerical reference. Lefty is rank 0 and
Righty is rank 1. Queued tuning runs of the reference path were
canceled to prioritize the device path.

The tensor boundary now supports nonblocking streams, pinned
asynchronous copies, graph capture on a caller-owned stream, and CUDA
dependency events. The new router captures BF16 projection, top-eight
selection and rank-owned packing. The routed FFN consumes those
device addresses directly, including the selection status, and
replays the existing EXL3 transforms, dequantized matvec, SwiGLU
and ascending expert accumulation. Parameters are immutable after
capture. Each compute stream can reuse one scratch arena across
layers.

The paired component gate passed on December 2. On both Sparks, the
routing graph replayed twice with changed activations, using events
to order a transfer stream and a compute stream. The EXL3 graph
then replayed twice against checkpoint layer 3 expert 0 on Lefty
and expert 1 on Righty. All four comparisons against the legacy
expert projection and host SwiGLU had zero squared relative L2.
This gate used one real expert per rank with synthetic router input.
It establishes component fidelity before the full-layer gate.

Initial staging selected an older router PTX that omitted the BF16
projection symbol. Regenerating PTX from the feature source fixed
that failure. The first real-expert replay also exposed an incorrect
LUT slot in the new matvec parameter image. The corrected binding
uses slot 18, as the kernel reads offset 144. Both ranks passed after
the correction. The Vyb compiler also duplicated inline extern C
declarations along converging import paths. Posting the CUDA
declarations in a binding module compiled and ran on the pinned
toolchain. On Godzilla, a direct CUDA control returned code 2 from
primary-context retention with 182 MiB free, so GPU validation ran
on the Sparks.

Build from the feature checkout with the pinned Vyb compiler. Run
from its staged copy on each Spark with `rank=0` or `rank=1`:

```bash
VYB_STDLIB="$vyb_root/stdlib" make -f native/Makefile VYB="$vyb_root/build/vyb" glm53-ptx
export VYB_STDLIB="$vyb_root/stdlib"
export VYBFORGE_ROUTE_TEST_RANK="$rank"
export GX_DIR=/srv/models/glm53-checkpoint
"$vyb_root/build/vyb" --module-path native/glm53 --module-path native/tensor \
    --module-path "$vyb_root/bindings/cuda" native/host/test_glm_device_route.vyb
"$vyb_root/build/vyb" --module-path native/glm53 --module-path native/tensor \
    --module-path native/json --module-path native/kernels --module-path native/torchload \
    --module-path "$vyb_root/stdlib/network" --module-path "$vyb_root/bindings/cuda" \
    native/host/test_glm_device_experts.vyb
```

The pinned Spark compiler SHA-256 is
`6784618e01b581af52cbcdbc42a6569e564ba500b96be542fc6510747f12d99f`.
Godzilla built PTX with `/tmp/vyb-multiline-borrow/build/vyb-short-circuit`.
The source archive and PTX checksums and four raw component logs are
under `native-diagnostics-20261201/device-route-v4`.

The existing native MTP diagnostic emitted a complete 12-ID code
receipt with 6 drafts and 5 acceptances on each rank. All 12 IDs
match the archived greedy code prefix. The launcher still returned
a failed result because its broader DSA projection-coverage predicate
was unsatisfied. The smoke gives acceptance evidence at one short
code prefix. It gives no release throughput or full numerical gate.

### Complete KDA layer replay

The device KDA layer chains attention hyperconnection, BF16 Q/K/V and
gate projections, convolution and recurrence, gated normalization and
output projection. It then runs the residual expansion, FFN
hyperconnection, expert routing and shared and routed FFNs. The rank
collective API orders routed output on a separate NCCL stream, overlaps
it with the shared expert, and joins before residual expansion.

The first full-layer gate ran on both Sparks on December 2. Each rank
passed two replays of the full KDA layer graph sequence with different
four-stream input vectors. All 16,384 output values per replay
matched the CPU hyperconnection calculation within 1e-12. The fixture
uses zero attention and FFN weights and local reduction so it checks
device wiring, carried-state execution and the residual calculation.
Real expert weights were separately checked in the component gate.
A full real-checkpoint layer and this path's live NCCL join still need
numerical validation before serving.

After building PTX as above, run on each Spark:

```bash
VYB_STDLIB="$vyb_root/stdlib" "$vyb_root/build/vyb" \
    --module-path native/glm53 --module-path native/tensor \
    --module-path "$vyb_root/bindings/cuda" native/host/test_glm_device_layer.vyb
```

The raw logs and staged source and PTX checksums are in
`native-diagnostics-20261201/device-layer-v1`.

### Real KDA state and stream-ordered NCCL

The native Vyb loader resolves and validates all 15 KDA checkpoint
tensors and stages them into one GPU allocation using pinned memory
and a caller-owned transfer stream. The graph keeps four BF16
projection matrices and their BF16 gate weights in checkpoint
order. It expands the small convolution, beta, normalization and
decay constants once during loading. Each replay reads its
previous recurrent state and convolution histories from the GPU.

Both Sparks passed the independent layer-0 KDA fixture on token IDs
13 and 10788. The steps use the carried state and histories of the
22-token prefill. Squared relative L2 was 3.5190392129329274e-13 and
4.8298088812685905e-13 on each Spark. The predeclared limit was 1e-9.
This comparison covers attention through its output projection.

The NCCL dependency test ran eight FP64 reductions of 4,096
elements on each rank. Each rank queued an independent transfer
before joining the communication event. All 65,536 checked values
matched exactly across the two ranks. This checks dependency
ordering with changing payloads. It does not measure overlap time.

Pack the existing independent oracle on Godzilla and stage its
three binary files with the built PTX and Vyb sources:

```bash
~/venvs/exl3/bin/python native/glm53/prep/pack_device_kda_fixture.py \
    ~/Projects/VybForge/native/out /mnt/apex/rick/vybforge/glm53-checkpoint \
    /tmp/vybforge-device-kda-fixture
export VYB_STDLIB="$vyb_root/stdlib"
export VYBFORGE_KDA_FIXTURE=/tmp/vybforge-device-kda-fixture
"$vyb_root/build/vyb" --module-path native/glm53 --module-path native/tensor \
    --module-path native/torchload --module-path native/json \
    --module-path "$vyb_root/bindings/cuda" native/host/test_glm_device_kda.vyb
```

Start the collective test on Lefty with `RANK=0`, followed by
Righty with `RANK=1`. Run from the staged checkout on each rank:

```bash
RANK="$rank" PORT=18439 PEER_IP=192.168.192.1 \
NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
VYB_STDLIB="$vyb_root/stdlib" "$vyb_root/build/vyb" \
    --module-path native/glm53 --module-path native/tensor \
    --module-path "$vyb_root/stdlib/network" --module-path "$vyb_root/bindings/cuda" \
    native/host/test_glm_device_collective.vyb
```

Raw logs and hashes are in
`native-diagnostics-20261201/device-resident-kda-comm-v1`.

### Full checkpoint layer 0

The device path now supports the checkpoint's 12,288-wide dense FFN
with unclamped SwiGLU. The loader stages the two hyperconnection
weights, their normalization constants and the three packed dense
matrices once per layer. The complete layer runs using resident
weights and state between request-level upload and readback.

On both Sparks, full checkpoint layer 0 matched the independent
oracle at every output coordinate for two consecutive decode rows
in aggregate squared relative L2 of 4.0328925599198686e-13 and
3.9196748010846491e-13. Each comparison covers all 16,384 values.
The tolerance was 1e-9. The resident KDA/MoE fixture also passed
again on the amended shared/dense FFN code.

Pack the same fixture as above, including `layer0.bin` and
`layer1.bin`. Run the KDA verification command with
`native/host/test_glm_device_dense.vyb` as its entry point.
The raw logs and hashes are stored in
`native-diagnostics-20261201/device-dense-v1`.

### Live DSA cache cursors

The resident DSA graph appends device-produced latent, index key
and gate rows using a request-owned device cursor. It then runs
the short-context index mask, absorbed query, latent attention
and value expansion using its fixed buffers. It can replay for
row counts up to 512 without rewriting kernel parameters.

Lefty and Righty both passed five consecutive replays with a
growing cache. The checked output crosses the first complete
four-row index pool and its first incomplete tail. The existing
DSA mask and MLA expanded-K/V comparisons also passed on both
ranks using the rebuilt PTX. The fixture feeds prepared synthetic
query and cache rows. Native checkpoint projection and the
complete DSA layer numerical gate remain open.

After building PTX, run on each Spark:

```bash
VYB_STDLIB="$vyb_root/stdlib" "$vyb_root/build/vyb" \
    --module-path native/glm53 --module-path native/tensor \
    --module-path "$vyb_root/bindings/cuda" native/host/test_glm_device_dsa.vyb
```

The raw logs and hashes are in `native-diagnostics-20261201/device-dsa-v1`.

### Checkpoint DSA projections and packed K/V

The resident DSA entry now captures BF16 query, latent, index
projections and output projection. Its loader keeps the checkpoint
K/V matrix in BF16 order and expands each load exactly for f64
absorption and value accumulation. The five small DSA normalization
and pool tensors are decoded from checkpoint BF16 once at startup.

Layer 3 attention passed five consecutive growing-context rows on
each Spark. All 4,096 attention output coordinates were compared to
the independent expanded K/V oracle on each row. Maximum squared
relative L2 was 1.2884728372238346e-12 against the fixed 1e-9 limit.
The resident cache growth and older mask and MLA tests also passed
with the same PTX. The wrapper that connects this attention stage
to routed MoE compiled. It is covered separately from this gate.

Pack the independent fixture on Godzilla and stage it on each Spark:

```bash
OPENBLAS_NUM_THREADS=12 ~/venvs/exl3/bin/python native/glm53/prep/pack_device_dsa_fixture.py \
    /mnt/apex/rick/vybforge/glm53-checkpoint /tmp/layer3.bin
VYBFORGE_DSA_FIXTURE=/tmp/layer3.bin VYB_STDLIB="$vyb_root/stdlib" \
    "$vyb_root/build/vyb" --module-path native/glm53 --module-path native/tensor \
    --module-path native/torchload --module-path native/json \
    --module-path "$vyb_root/bindings/cuda" native/host/test_glm_device_dsa_checkpoint.vyb
```

The raw logs and hashes are in
`native-diagnostics-20261201/device-dsa-checkpoint-v1`.

### Full checkpoint layer 3 across the pair

The startup loader places all 144 owned experts per rank into one
device allocation and builds its nine-pointer table. Each rank
holds 1,817,247,744 packed weight bytes for layer 3. The ownership
test checked all 2,592 pointers, including every peer entry, and
compared a sampled tail expert against checkpoint bytes.

The complete routed layer gate starts with the independent 22-row
prefill caches and runs tokens 13 and 10788. Both ranks passed
the attention and residual gates. The maximum squared relative
L2 for attention was 8.863587105796128e-13. The resident residual
matched the archived native Vyb result at a maximum of
5.5749810045013823e-13. It also passed the original independent
oracle's 2e-4 digest gate.

The first attempt added a 1e-8 elementwise-vector squared relative
L2 limit against the independent EXL3 oracle. It rejected the
second residual at 2.9341289630826623e-8. The archived original
Vyb residue differs from the independent oracle by
2.9337125347392812e-8 for that row. The rerun keeps the independent
oracle's established digest gate and requires a separate 1e-9
squared relative L2 comparison against the original native Vyb
arrays. Both comparisons are reported. The second layer replay
took 29–30 ms wall time, including its input upload and output
readback. This is a single-layer teacher-forced measurement.

Pack the layer fixture on Godzilla with the existing independent
`gold_l3dec_*` files and the original `l3dec_vyb.txt` capture:

```bash
~/venvs/exl3/bin/python native/glm53/prep/pack_device_routed_fixture.py \
    ~/Projects/VybForge/native/out /mnt/apex/rick/vybforge/glm53-checkpoint \
    /tmp/vybforge-device-routed-fixture
```

Run the paired collective command above on port 18443. Add
`--module-path native/json --module-path native/torchload`, set
`VYBFORGE_ROUTED_FIXTURE` to the staged fixture directory on
each Spark, and select `native/host/test_glm_device_routed_layer.vyb`.
Raw logs and hashes are in
`native-diagnostics-20261201/device-routed-layer-v2`. The first
failed comparison is retained in `device-routed-layer-v1`.

### Full native greedy generation smoke

The resident stack now loads all 45 layers and holds token
embeddings, KDA state, DSA state and both vocabulary shards on
the devices. Each rank owns half of the routed experts. The GPU
embeds the selected token, advances the DSA cursor, and performs
final normalization and rank-wise vocabulary selection. The host
reads only each completed token ID during greedy generation.

The first full-stack attempt with per-layer metadata resolution
was stopped after it reached layer 14 on Lefty and layer 24 on
Righty. The loader was CPU-bound on both ranks. A native one-pass
planner matched all 54,432 routed tensor locations per rank
against the independently archived shard plan. The decoder now
collects the small non-expert catalog in the same header pass and
uses it for startup. This avoids repeated index and header scans.

The source and PTX snapshot in `device-greedy-code-16-v2` ran all 45
layers on both Sparks with the frozen 60-token code prompt. Both
ranks completed. All 16 emitted IDs match the prefix from the
archived legacy greedy request. Engine output recorded 1.53453
tokens/s over the 15 inter-emission intervals. TTFT after the
request began was 39,387 ms. This short diagnostic timing is
recorded as `timing_source=engine_emit`. The native throughput
verifier rejects engine-timed receipts for release. A synthetic
CPU test rejected engine-timed traces and accepted caller traces
with the same crafted arrivals.

One warmed decode pass had 667.144 ms across the stack on Lefty
and 666.709 ms on Righty. On Lefty the three dense layers used
21.506 ms, 31 KDA MoE layers used 478.424 ms, and 11 DSA MoE
layers used 167.214 ms. These CUDA event intervals include
dependencies on the communication stream. They are one pass
and should not be used to estimate percentiles.

Reproduce the diagnostic from Godzilla with the pinned compiler:

```bash
VYB_STDLIB="$vyb_root/stdlib" make -f native/Makefile VYB="$vyb_root/build/vyb" glm53-ptx
VYBFORGE_DEVICE_PROFILE=1 bash scripts/device_pair.sh code 16 resident-code-smoke
```

Use `native/host/glm_device_receipt.vyb` with
`VYBFORGE_DEVICE_LEFT_LOG`, `VYBFORGE_DEVICE_RIGHT_LOG`,
`VYBFORGE_DEVICE_RECEIPT` and `VYBFORGE_DEVICE_REFERENCE` to
reproduce the token-prefix check. Pass `--module-path native/glm53
--module-path native/json --module-path native/tokenizer`.
Raw rank and parity logs, the exact staged source archive hash,
PTX hashes and sampled layer timings are stored in
`native-diagnostics-20261201/device-greedy-code-16-v2`. The
earlier startup and I/O samples are in `device-stack-45-v1`.

### Caller-side paired HTTP baseline

The resident server accepts one interactive stream at a time on
Lefty's loopback endpoint. It forwards the validated request over
the private link to Righty and emits the completion marker after
both ranks finish. The benchmark records caller arrivals and leaves
the model loaded for all eight requests. Three runs each use the
frozen code and math prompts. One request each uses the longer
code and math contexts.

The three code requests each emitted 160 tokens, with 144 measured
after warmup. All three emitted the same token IDs. The caller
median was 1.51434 tokens/s.

| Code run | Prompt tokens | Emitted | Measured | Tokens/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 60 | 160 | 144 | 1.51396 | 38,511 | 660 | 684 |
| 2 | 60 | 160 | 144 | 1.51827 | 38,676 | 658 | 681 |
| 3 | 60 | 160 | 144 | 1.51434 | 38,940 | 659 | 685 |

Both ranks returned a completion marker for each request. The
CUDA per-process sample during the first decode was 90,409 MiB
on each rank. The first request's Linux RSS high-water marks were
2,311,340 KiB on Lefty and 2,308,148 KiB on Righty. CUDA's device-wide
used samples also include coherent-memory activity from the host.

The three math requests used 82 input tokens and had a caller median
of 1.51747 tokens/s. All three emitted the same token IDs.

| Math run | Prompt tokens | Emitted | Measured | Tokens/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 82 | 160 | 144 | 1.51747 | 52,892 | 660 | 684 |
| 2 | 82 | 160 | 144 | 1.51804 | 52,863 | 659 | 682 |
| 3 | 82 | 160 | 144 | 1.51684 | 52,863 | 660 | 683 |

The math comparison against archived legacy greedy first differed at
index 5. The archived TensorFold reasoning response, re-tokenized with
the frozen checkpoint tokenizer, shares 47 initial IDs with the resident
engine and five with legacy Vyb. The first mismatch and raw caller traces
are included with the coding receipts.

The 185-token coding context emitted 160 tokens with 144 measured.
It reached 1.49741 tokens/s with TTFT 120,288 ms and decode p50/p95
of 668/698 ms. The longer math context used 202 input tokens and emitted 160 at 1.50327 tokens/s, with 131,068 ms TTFT and
663/694 ms decode p50/p95. Each longer context was run once. Both ranks
reported completion after all eight requests. The launcher then hit a
shell parse error after its script changed in the active worktree.
The caller receipts and both rank completion markers were recovered.

The exact comparison against the archived legacy greedy code
started to differ at index 22, where the legacy engine selected
2884 and the resident engine selected 1128. Re-tokenizing the
independent archived TensorFold reasoning with the pinned tokenizer
matched the resident stream through 74 tokens and the legacy
stream through 22. The new stream still needs the full numerical
gate. The caller receipt is a performance baseline and does not
satisfy the release fidelity predicate.

From Godzilla, build PTX and run the paired caller benchmark:

```bash
VYB_STDLIB="$vyb_root/stdlib" make -f native/Makefile VYB="$vyb_root/build/vyb" glm53-ptx
VYBFORGE_DEVICE_HTTP=1 bash scripts/device_pair.sh code 160 resident-http-baseline
```

The first run is in
`native-diagnostics-20261201/device-http-baseline-v1`.
It includes caller receipts, server logs, GPU memory samples and
the SHA-256 of the exact staged source archive. The greedy
comparison uses the native verifier with
`VYBFORGE_BENCH_PARITY_CANDIDATE_MODE=greedy`.

The [coding receipts](benchmarks/2026-12-02-spark-resident-http)
include all three caller traces, client logs, the legacy comparison,
and the per-rank process memory samples. The run was staged from
c1651e6 with the HTTP changes. The generator in the staged archive
is byte-identical to the HTTP entry point committed in 902fa70.
The input manifest preserves the staged archive and PTX digests.

### Resident 45-layer numerical capture

The resident diagnostic writes the original f64 fixture format with 45
prefill layer tensors, one rank-local head, and two decode rows with all
45 layer tensors and their heads. It copies post-layer rows into distinct
pinned offsets on the compute stream and joins once per phase. The
serving path uses its existing executable graphs without those copies.

From Godzilla, with the standard PTX build in place:

```bash
bash scripts/device_gate_pair.sh numerical-v1 "$artifact_root/device-numeric-v1"
VYBFORGE_GATE_REFERENCE="$artifact_root/live-metadata-borrow-gate-01" \
VYBFORGE_GATE_CANDIDATE="$artifact_root/device-numeric-v1" \
VYB_STDLIB="$vyb_root/stdlib" "$vyb_root/build/vyb" \
  --module-path native/glm53 native/host/glm_numerical_gate.vyb
```

The capture entry point compiled on Godzilla. The paired capture and
comparison are pending. Keep the existing fixed relative L2-squared
tolerance of 1e-6 alongside the separate greedy token comparison. Set
`VYBFORGE_GATE_DIAGNOSE=1` to report all 138 frame errors on each rank.
The diagnostic returned success for identical archived captures and
located an injected failure at rank 0, prefill layer 0 with exit status 1.

### Warmed GPU trace

Capture the fifth generated-token step on both ranks with:

```bash
VYBFORGE_DEVICE_NSYS=1 bash scripts/device_pair.sh code 8 resident-nsys
```

The launcher uses Nsight Systems CUDA graph node tracing and returns the
per-rank reports. Use `nsys stats --report cuda_gpu_kern_sum,cuda_api_sum`
to identify expensive kernels and CPU calls, then inspect the CUDA
timeline to account for overlap and idle time. Node tracing changes
timing and is suitable for diagnosis. Use the uninstrumented HTTP
receipts for throughput claims. The trace entry point compiled on
Godzilla and the paired trace is queued behind the caller benchmark.

### Coalesced BF16 projection path

Paired Nsight diagnostics on one warmed code token recorded BF16
projection kernel sums of 166.106 ms on Lefty and 166.779 ms on Righty.
The routed EXL3 kernel sums were 212.693 ms and 219.021 ms. NCCL
all-reduce kernel occupancy was about 80 ms per rank, with long waits
on some layers. Kernel durations can overlap across streams.

The checkpoint places BF16 projections in output-major order. The
coalesced path transposes those BF16 words once during device loading.
It reuses one bounded staging allocation, and preserves the eight
split boundaries, FP32 multiply and add order, and widening reduction.

The real layer-0 query matrix probe compared all 65,536 split-K
partials exactly on both ranks. Median effective weight bandwidth:

| GPU | Checkpoint GB/s | Coalesced GB/s |
| --- | ---: | ---: |
| Lefty | 92.39 | 200.23 |
| Righty | 105.38 | 222.22 |

This measures one projection. Full-stack parity and timing started
separately from the checked-in coalesced loader:

```bash
VYB_STDLIB="$vyb_root/stdlib" make -f native/Makefile VYB="$vyb_root/build/vyb" glm53-ptx
VYBFORGE_DEVICE_BF16_LAYOUT=coalesced bash scripts/device_gate_pair.sh numerical-bf16-coalesced-v1 "$artifact_root/device-numeric-bf16-coalesced-v1"
VYBFORGE_DEVICE_BF16_LAYOUT=coalesced VYBFORGE_DEVICE_PROFILE=1 bash scripts/device_pair.sh code 16 bf16-coalesced-code-16-v1
```

The existing checkpoint-layout resident capture matched all 46 prefill
frames on each rank, with maximum squared relative L2 of 3.55506e-12.
All 92 decode frames per rank failed the frozen legacy comparison.
The first error was 0.01959017 at decode step 0, layer 0, on both ranks.
The BF16 layout comparison uses the checkpoint-layout resident capture
to isolate the new memory layout. Fidelity still requires resolution of
the resident-versus-legacy decode difference.

[Diagnostic receipts](benchmarks/2026-12-02-spark-resident-diagnostics)
include both traces' kernel summaries, the projection parity and timing
logs, and the full numerical gate report.

The independent checkpoint layer-0 oracle localized the first failure.
On both ranks the resident relative L2-squared error was 3.65e-13 and
2.97e-13 for the two decode rows. The archived metadata-borrow and
routed-eager captures both differed from the independent oracle by
0.0193 and 0.00662 on those rows. The error starts in the legacy decode
reference at layer 0. This oracle covers one layer. Full-model fidelity
still needs independent evidence through the subsequent layers.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  python native/glm53/prep/check_device_gate_layer0.py "$checkpoint" \
  "$artifact_root/device-numeric-v1" \
  "$artifact_root/live-metadata-borrow-gate-01" \
  "$artifact_root/live-routed-eager-gate-01"
```

### Four-row target verification on Lefty and Righty

The completed coalesced single-stream serving run at 766d3bc emitted
160 tokens per request with 144 measured. The longer coding and math
prompts delivered 1.65979 and 1.65935 tokens/s. Both had p95 decode
latency of 620 ms. Coding time to first token was 109,169 ms and math
was 119,218 ms. Every longer-context token ID matched the prior resident
run. The three-trial medians at shorter contexts remain 1.68228 and
1.66786 tokens/s.

The earlier TensorFold diagnostic control used the identical 60-token
coding and 82-token math prompts on this pair. Its runtime reported
160 output tokens in 3.3105 and 3.7228 seconds of decode, or 48.33 and
42.98 tokens/s. That is a single run per workload using TensorFold
timers. It reported 3.058 and 2.565 output tokens per round. At those
acceptance rates a 100 tokens/s engine needs roughly 31 and 26 ms per
complete round. The control uses its own serving and arithmetic paths.

The coalesced Nsight capture includes one warmed coding token. Kernel
duration sums overlap between streams. The active GPU span and idle
gaps are unions over kernels and copies.

| Measure | Lefty (ms) | Righty (ms) |
|---|---:|---:|
| GPU span | 540.187 | 578.807 |
| Gaps between GPU operations | 2.175 | 2.282 |
| Routed EXL3 projections and transforms | 321.070 | 225.335 |
| BF16 projections and FFN activation | 81.066 | 85.975 |
| NCCL execution and rank waits | 44.823 | 171.931 |
| Expert routing | 25.484 | 26.473 |
| Host graph launch API sum | 5.853 | 5.937 |

The rank duration skew makes per-layer synchronization expensive.
The next EXL3 experiment targets both packed staging and CTA count
before trying additional host-side changes.

Paired checkpoint sublayer tests were bit-exact. A four-row dense
FFN took roughly 1.9–2.3 ms batched and 7.1–7.6 ms sequential.
KDA took roughly 4.1–4.5 ms batched and 8.4–9.0 ms sequential.
The real first three layers took about 20–21 ms batched and
55–56 ms sequential. The alternate KDA beta launch preserved
64 head sums but increased its isolated Righty time from 0.269
ms to 0.297 ms. Keep the default.

The layer-3 grouped MoE test at 652333e matched all 65,536 residuals on
each rank. Each rank handled 16 assignments, grouped into 8 experts on
Lefty and 7 on Righty. Grouped wall-clock GPU events recorded about
33.0 ms for four rows against 73.3–73.6 ms for four sequential passes.
The fixture includes repeated activations. It measures a sublayer.

The first full-stack four-row architecture at 313e8f9 and the version
with shared DSA projections at b0f200f both match the 138-tensor
scalar capture on each rank byte for byte. The DSA-batched width-four
target windows took 1,307–1,314 ms per window across three trials of
five timed windows. These checkpoint rows are teacher-forced. Even
four accepted tokens per window would cap that path at about 3.1
tokens/s before MTP and caller costs.

The KDA prefix probe at 3181488 matched every byte of the 8,978,432-byte
recurrence and convolution state for accepted lengths one, two and
three. Commit 0b30bda tests complete trunk rollback using deliberate
wrong suffixes. Commit 24b9852 connects the native lookup proposal
control to the real generator with four-row target verification.
The MTP draft layer remains separate work. Commit 8256fd5 adds the
EXL3 candidate that shares a packed 16-row tile across two existing
K splits while retaining the two original FP32 partial sums.

```bash
# Build each worktree with the pinned native Vyb compiler.
make -f native/Makefile VYB="$VYB" glm53-ptx

# Capture the four-row gate on the paired nodes.
VYBFORGE_DEVICE_BF16_LAYOUT=coalesced VYBFORGE_DEVICE_GATE_ROWS=4 \
  bash scripts/device_gate_pair.sh RUN_NAME "$artifact_root/RUN_NAME"

# Exercise state rollback in the same fixture.
VYBFORGE_DEVICE_BF16_LAYOUT=coalesced VYBFORGE_DEVICE_GATE_ROWS=4 \
  VYBFORGE_DEVICE_GATE_ROLLBACK=1 \
  bash scripts/device_gate_pair.sh ROLLBACK_RUN "$artifact_root/ROLLBACK_RUN"

# Execute native lookup proposals as a draft diagnostic.
VYBFORGE_DEVICE_BF16_LAYOUT=coalesced VYBFORGE_DEVICE_SPEC_MODE=lookup \
  bash scripts/device_pair.sh code 160 LOOKUP_RUN
```

Diagnostic receipts and capture checksums are under
[the paired window benchmark](benchmarks/2026-12-02-spark-window/).
The raw numeric files and Nsight reports are on Godzilla under
`artifacts/tp2/native-diagnostics-20261201` in the main VybForge checkout.
The next paired experiments compare EXL3 with identical grouped routes
and check the 160 emitted lookup IDs against the saved greedy output.

### Exact EXL3 decode without the lookup table

The full rollback fixture at 0b30bda retained one, two and three rows
across intentionally false suffixes. Both ranks matched all 138
tensors in the scalar capture byte for byte. The lookup generation
control at 24b9852 matched all 160 caller IDs with the scalar coding
receipt. It delivered only 0.69643 tokens/s over 144 measured rows.
Lookup proposed 30 tokens and the target accepted 10 over 149 rounds.
Its p50 and p95 arrival gaps were 1,517 ms and 1,588 ms. A fixed
four-row window wastes most rows when proposals are scarce.

Commit 833f84e builds scalar and four-row graph descriptors from
the same loaded layer images. Both views use the same KDA state
and DSA cache. The opt-in lookup hybrid uses scalar decode when
fewer than three proposals are available. The paired generation
comparison is queued.

The paired tile experiment passed all 65,536 residual values on both
ranks. In the adjacent-tile-only ABBA, grouped measured roughly
32.4–32.7 ms and paired tiles measured 32.2 ms. The trellis bit mask
restricts each binary16 component to exponents 12 through 15. The
LUT-free candidate computes the exact sum as signed fixed-point
integers scaled by 2^-13. The offline test exhausted all 65,536
possible trellis words, and the resulting float32 value matched
binary16 conversion and addition bit for bit.

| Four-row layer-3 ABBA | Grouped control (ms) | Candidate (ms) |
| --- | ---: | ---: |
| Same CTA, two splits | 32.4–32.7 | 32.2 |
| Two splits, signed fixed-point decode | 18.7–19.1 | 6.35–6.37 |
| Fixed-point device worker grid | 24.7–24.9 | 5.72–5.77 |

The controls had different timings across runs. Compare the candidate
with the control measured in that ABBA. Both fixed-point candidates
passed the bit comparator. Commit 58c5e66 exposes the LUT-free paired
kernel in the scalar and verification graphs via
`VYBFORGE_DEVICE_EXL3_STAGE=paired-fixed`. Both the full scalar
45-layer gate and the eight-request caller suite are staged from that
commit. The worker launch remains in the layer probe.

```bash
VYBFORGE_DEVICE_BF16_LAYOUT=coalesced VYBFORGE_DEVICE_EXL3_STAGE=paired-fixed \
  bash scripts/device_gate_pair.sh paired-fixed-full-v1 "$artifact_root/device-paired-fixed-full-v1"
VYBFORGE_DEVICE_BF16_LAYOUT=coalesced VYBFORGE_DEVICE_EXL3_STAGE=paired-fixed \
  VYBFORGE_DEVICE_HTTP=1 VYBFORGE_DEVICE_ARTIFACTS="$artifact_root/device-paired-fixed-http-v1" \
  bash scripts/device_pair.sh code 160 paired-fixed-http-v1
```

The paired bandwidth probe measured about 226 GB/s streaming reads
on each Spark. For the current mostly replicated projection layout,
the read-once calculation is 18.06 GB of active checkpoint weights
per rank, or about 80 ms per traversal on that sustained bandwidth.
Four accepted rows would give about 50 tokens/s in that idealized
memory-only calculation. Wider verified windows, less duplicated
weight traffic, or both are needed for 100 tokens/s. The calculation
applies to the current weight placement.

The native MTP input graph in 9fa16d8 loads checkpoint normalization
and input projection weights, then composes the supplied normalized
trunk hidden state and token embedding on the GPU. The independent
FP64 fixture is generated by `native/glm53/prep/device_mtp_input_fixture.py`.
The paired fixture comparison is queued.

### Caller throughput doubled with the LUT-free EXL3 kernel

The clean pushed commit 58c5e66 ran the native 45-layer model on
both Sparks in a single interactive stream. The scalar numerical
capture matched each original 138-tensor rank file byte for byte.
The HTTP verifier matched all 160 token IDs in each of eight requests,
including the longer contexts. Both ranks completed all eight.

| Workload | Run | Tokens/s | TTFT (ms) | Decode p50 (ms) | Decode p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code, 60 prompt tokens | 1 | 3.37973 | 17,196 | 294 | 307 |
| Code, 60 prompt tokens | 2 | 3.37616 | 17,163 | 295 | 312 |
| Code, 60 prompt tokens | 3 | 3.36748 | 17,188 | 295 | 310 |
| Math, 82 prompt tokens | 1 | 3.35157 | 23,529 | 297 | 311 |
| Math, 82 prompt tokens | 2 | 3.35055 | 23,533 | 297 | 310 |
| Math, 82 prompt tokens | 3 | 3.28610 | 23,763 | 304 | 320 |
| Longer code | 1 | 3.30738 | 53,627 | 301 | 313 |
| Longer math | 1 | 3.30738 | 58,432 | 301 | 313 |

Every request emitted 160 tokens. Timing uses the last 144
caller-observed arrivals. The short-context medians were 3.37616
and 3.35055 tokens/s, both about twice the earlier coalesced
serving baseline. See the [caller receipts](benchmarks/2026-12-02-spark-paired-fixed-http/)
for the source hash, input checksums, raw rank logs, memory samples,
caller events, parity records and rerun report. The 100 tokens/s
release predicate still fails.

The MTP checkpoint input probe passed on both ranks with squared
relative L2 of 7.7449970e-13. The first independent attention fixture
grouped its value weights into 128 heads of 128 channels. Commit
corrected that to the checkpoint layout of 64 heads with 256 value
channels. The corrected paired attention probe is queued.

Commit 6aa35be executes the rest of layer 45 on the paired GPUs,
including its routed residual, checkpoint shared-head norm and
distributed vocabulary pick. Commit 8df2f81 composes it with the
resident target at width two. It populates the draft cache from
the prompt and updates it for accepted tokens. The frozen 160-token
coding pilot is queued. The draft-and-target path is opt-in via
`VYBFORGE_DEVICE_SPEC_MODE=mtp`.

Commit d052b45 shares projection weights across eight causal rows
and adds wide output-head and rollback coverage. Build and PTX
assembly passed. The full paired gate is queued with the fixed-point
EXL3 stage. Commit 11f2851 also queues bitwise and timed comparisons
of the replicated KDA query matrix and a two-rank column-sharded
projection including NCCL exchange. The post-fix Nsight trace is
staged from the exact caller benchmark commit.
### Native one-token MTP improves the full paired suite

The clean aba6461 run delivered median caller throughput of 4.14520
accepted tokens/s on code and 4.10900 on math across three requests
each. All eight code, math and extended-context requests matched
greedy token for token. Both Sparks completed the suite.
[Paired HTTP measurements and commands](benchmarks/2026-12-02-spark-mtp-http/).

The eight-row numerical gate at d052b45 matched the original
138-tensor capture byte for byte on both ranks with the fixed-point
EXL3 kernel, and measured 0.922–0.930 s per teacher-forced window.
The real code run at width eight matched all 160 output IDs and
delivered 2.47491 accepted tokens/s over 144 measured tokens. The
engine accepted 102 of 377 proposals, and drafting used 5.71 s.
Continue using the measured two-row path while reducing the target
window cost.

The fixed scalar Nsight trace attributes 82 ms to BF16 projection
and FFN work, 79–84 ms to routed EXL3, 32–34 ms each to expert
routing and hyperconnections, 25–32 ms to NCCL, 24 ms to KDA
preparation and recurrence, and 9.6 ms to DSA. Only 2.2 ms on
rank 0 fell between the scheduled GPU operations. The trace receipt is
[here](benchmarks/2026-12-02-spark-mtp-http/critical-path.log).

KDA head sharding at f168cd7 matched both complete 45-layer gate
captures byte for byte. The isolated checkpoint probe moved a one-row
layer from about 2.08 ms to 1.53 ms including the rank-ordered NCCL
exchange. The DSA sharding probe at 0657a2f matched 20,480 output
values on each rank and moved from about 1.95–2.18 ms to 1.43–1.62 ms
with NCCL. Parallel Sinkhorn at 80b65d2 matched 16,464 values per
rank and moved from 0.321–0.338 ms to 0.183–0.190 ms for four rows.
Direct trellis extraction matched 65,536 values per rank. Its
measured times overlapped paired fixed-point.

Vyb f9f5fd7a adds native packed BF16 MMA lowering. The initial
VybForge kernel reconstructed the tested FP32 inputs from three BF16
limbs and produced squared relative L2 of 1.94e-13 against the
existing projection. Against the independent FP64 sample oracle,
its squared error was 3.61e-12 versus 1.64e-12 for the current
projection, so the probe failed. ba9bbec uses FP64 tile subtotals
and is queued for a paired retry.

### Head sharding and fused expert computation

The clean 471c7e2 build with exact KDA head sharding, parallel Sinkhorn
and direct trellis extraction matched both complete numerical captures.
The [paired HTTP receipt](benchmarks/2026-12-02-spark-sharded-mtp-http/)
records median 4.56216 accepted tokens/s for code and 4.51397 for math,
both up about 10% from the first native MTP HTTP suite. Both ranks
completed all eight requests, and every emitted ID matched the greedy
receipts. The separate DSA scalar gate at 1f8f231 also matched all
138 tensors per rank byte for byte.

The BF16 tensor-core retry at ba9bbec passed its accuracy gate on both
Sparks. Its squared sampled error was 1.21e-13 versus 1.64e-12 for the
existing projection against independent FP64. Timings were about
0.43–0.44 ms for MMA and 0.34 ms for the existing scalar batched
projection. The candidate remains outside serving.

The fused EXL3 trellis kernel at 466f678 uses native half unpacking
and omits the decoded shared slab. At b6cabc7, one CUDA block loads
eight K strips and preserves the exact partial positions. Both Sparks
matched all 65,536 fixture values. The four-row MoE experiment took
about 3.7 ms with the wider kernel, versus 6.2 ms paired fixed-point.
The full batched rollback gate is queued.

5f87601 keeps the proposal IDs on the GPU through target submission.
The new four-row real generation experiment measures acceptance and
throughput against the frozen 160-ID code trace. c8f1082 opens the
checkpoint shards once and overlaps CPU reads with CUDA transfers via
two pinned slots. ad2c55c queues the shared BF16 expert and routed
experts on independent streams, joining both before residual updates.
The standalone loader and overlap 45-layer gates are queued.

### EXL3 reduction in one GPU block

bb73a49 removes the global intermediate array between trellis matvec
and reduction. Its four-row checkpoint MoE test matched 65,536 values
on each Spark. The fused kernel measured 2.10–2.41 ms per layer across
the two ranks in that fixture. The paired fixed-point control measured
6.10–6.19 ms. The full scalar gate matched each 138-tensor numerical
capture exactly. The [paired CLI coding pilot](benchmarks/2026-12-02-spark-fused-reduce-pilot/)
emitted 160 tokens, matched every greedy ID and sustained 7.50704
accepted tokens/s over the last 144 caller-observed arrivals.
The two-row pilot accepted 70 of 88 drafts over 89 rounds.

The prior eight-strip fused kernel also passed the full four-row
checkpoint comparison and rollback at all three shorter prefixes.
The warmed four-row verification means were 365.10–368.06 ms for
five windows per trial. Both versions of that gate used the shared
physical checkpoint and rank-local KDA and DSA heads. The code and
math HTTP suites for both fused kernel variants are running from
detached snapshots with the recorded compiler.

Running launchers from the mutable development worktree allowed
Bash to resume at a changed byte offset after the pair lock. The
reruns use frozen worktrees. Renaming numerical captures after a
complete transfer prevents downstream comparisons from consuming
partially copied files. The pipelined loader matched the full
numerical captures. Its recorded expert-load times were 92.71 s on
Lefty and 58.92 s on Righty in the first isolated run.

The router warp reduction at a10fc3f produced identical routing
IDs and FP64 weights and reduced two-row selection from 0.031–0.033
ms to 0.019–0.020 ms. The staged projection was also exact, helped
one row, and produced overlapping times for four rows. The KDA beta
batch initially failed the retained-prefix gate because convolution
normalized the shared scratch beta instead of the matching row.
84185ce passes the row pointer into that normalization and retains the
original kernel entry for legacy callers. A paired retry is queued.

Vyb commit 913535a8 fixes fixed-array indexing on borrowed struct
fields and array values returned by functions. The repro passed both
object compilation and JIT, and the native Vyb array suite passed
10 of 10 tests.

The eight-strip kernel at bb73a49 delivered paired HTTP medians of
6.52115 accepted tok/s on code and 6.45248 on math. Extended code and
math measured 6.66667 and 6.15595. Both ranks completed eight requests
and every emitted token matched greedy. The scalar and batched
captures matched all 138 tensors, including all three rollback
prefixes. [HTTP receipts](benchmarks/2026-12-02-spark-fused-wide-http/).

The fused-reduction HTTP suite reached 7.51056 and 7.42230 accepted
tokens/s median for code and math. The extended workloads measured
7.62147 and 7.04467. Every request matched all 160 greedy token IDs.
The [repeated caller receipts](benchmarks/2026-12-02-spark-fused-reduce-http/)
include the raw events and both rank logs. The four-row CLI pilot
accepted 98 of 178 proposals, reached 7.40588 tok/s with exact
greedy parity, and reported 5.567 seconds to its first output.
The faster two-row CLI pilot accepted 70 of 88.

The first fused-reduction speculative Nsight capture used a19c39a.
On Lefty it recorded 226.575 ms of CUDA span, 74.718 ms of BF16
and FFN, 38.034 ms of KDA, 33.074 ms of routed EXL3, 26.193 ms of
routing and 18.304 ms of hyperconnections. GPU gaps totaled 3.008
ms. Righty's first AllReduce spent 57.667 ms waiting and dominated
its 283.989 ms trace. A synchronized-start capture is needed before
using that rank wait as a serving estimate. The nominal routed
checkpoint reads for this two-row window were 3.975 GB on Lefty and
3.685 GB on Righty. The raw Nsight reports are in the Godzilla
artifact directory `device-fused-reduce-native-profile-v1`.
[Trace accounting](benchmarks/2026-12-02-spark-fused-reduce-http/critical-path.log).

The GPU draft handoff and acceptance report passed all twelve
edge cases on both Sparks. The KDA beta retry passed all three
retained prefixes, attention outputs and final state on both ranks.
The reduced two-row EXL3 shared arena also passed the fixture and
measured about 1.78 ms versus 1.93–1.98 ms with the larger arena.

### Rotating state and GPU acceptance

fee32fc reached 8.92968 accepted tok/s median on code and 8.84684 on
math over three 160-token HTTP requests per workload. Extended-context
runs reached 9.03785 code and 8.34299 math. The full numerical gate
and rotating-state rollback matched on both ranks, and all eight
requests had exact 160-token greedy parity.
[Caller and rollback receipts](benchmarks/2026-12-02-spark-rotating-http/).

The coalesced checkpoint DMA loader passed its paired scalar gate.
Building the general checkpoint plan still took 105.067 s on Lefty
and 138.916 s on Righty in that gate, exceeding the 72.426 and
62.513 s spent reading and transferring expert tensors. On Godzilla,
the native offset scanner at 9605f7d matched the general parser on all
150,226 tensors across 83 shards. The parser times in that matched
probe were 2.985 s streaming and 400.325 s generic. The paired
startup and synchronized CUDA trace are queued from the clean commit.

Rank-local shared expert weight loading and ordered output gathering
matched the layer checkpoint. The isolated one-row measurement
included NCCL and took 0.204–0.217 ms versus 0.309–0.311 ms for the
replicated projection. The four-row values were 0.340–0.365 ms and
about 0.38 ms. Sharing the exact hyperconnection norm reduced
duplicate arithmetic but slowed the isolated four-row fixture, so
the integrated caller benchmark kept the established projection.


### Streaming checkpoint plan and single MoE exchange

The paired 45-layer gate read all 83 shards with the streaming offset
scanner and matched 138 tensors byte for byte on each Spark. All three
rollback lengths passed. Checkpoint planning was 1.375 seconds on
Lefty and 1.292 seconds on Righty. Total stack startup was 90.244 and
57.256 seconds, with expert load and DMA dominating.

The aligned two-row speculative trace spans 193.12 ms on each rank
after excluding the profiler rendezvous. BF16 and FFN occupy 57.51–61.10
ms exclusively and overlap routed EXL3 another 21.90–22.72 ms. CUDA gaps
are under 2.5 ms per rank. The paired-column BF16 candidate preserves
the result but regresses isolated one- and two-row timing.

76ab142 combines routed FP64 output and ordered shared-expert FP32 partials
in a single paired gather. A clean build passed the 45-layer numerical
and rollback gates on both Sparks. Four-row verification averaged
226.8–232.1 ms per trial against 228.2–234.6 ms in the replicated control
gate. Its repeated HTTP benchmark reached 9.16322 accepted tok/s on code
and 9.09895 on math. Every request matched all 160 greedy token IDs.

The packed vocabulary probe at 8153471 matched every logit and both
local candidates for one-row and two-row inputs on each rank. The
A/B/B/A GPU times were 2.97–3.31 ms packed versus 6.07–6.60 ms
for the original. 55f04df enables packed vocabulary graphs with
VYBFORGE_DEVICE_HEAD_PACKED=1. It is running the repeated paired suite.
dc49d22 queues a two-row BF16 load-pipelining probe with unchanged
split boundaries and arithmetic.
[Gate and trace receipts](benchmarks/2026-12-03-spark-startup-and-exchange/).


### Packed vocabulary integrated serving

55f04df ran on both Sparks after a clean detached build. Both ranks
matched all 138 captures and passed all three rollback prefixes.
All eight HTTP requests matched all 160 emitted greedy tokens.
The medians were 9.52255 accepted tok/s on code and 9.46310 on math.
Extended workloads reached 9.60640 and 8.89383. The packed vocabulary
path stays behind VYBFORGE_DEVICE_HEAD_PACKED for these measurements.
[Paired serving receipts](benchmarks/2026-12-03-spark-packed-head-http/).

The first two-row BF16 unroll failed exact comparison. Its inline
ld_f32 calls widened intermediate arithmetic. The corrected 5ebfad5
uses ld_f32n and the compiled kernel uses FP32 multiplies and adds.
The paired checks cover 4,096 columns and a 128-column group shaped
like KDA decay and gate projections. The aligned trace recorded
101 eight-block BF16 launches totaling 12.051 ms on Lefty.

596bac2 starts the shared expert before router projection, with both
graphs waiting on the normalized hidden state. The detached paired gate
and repeated serving check are queued. Router weight reuse across
two rows and column-local EXL3 trellis layouts are separate timing
experiments, each requiring exact output comparison first.


### Shared expert starts at the activation dependency

596bac2 matched all 138 capture tensors and all three four-row rollback
lengths. At two-row verification, code and math medians reached 9.70481
and 9.60448 accepted tok/s. Four rows reached 9.40255 and 9.73894. All
16 requests matched all 160 greedy token IDs. Four rows decreased
first-token time and increased the p95 gap between emitted tokens.
[HTTP and microbenchmark receipts](benchmarks/2026-12-03-spark-early-shared/).

Full-width BF16 unrolling preserved the original split arithmetic and
showed overlapping timings. The narrow 32-thread case was slower.
The two-row router and EXL3 trellis-layout probes were exact, with
timings that overlap established kernels. The cyclic EXL3 word reuse
passed the 32,768-value routed comparison on both Sparks.

Lossless BF16 packed the Q projection shards into 25,912,128 and
25,889,728 bytes, down from 33,554,432 bytes each. Both ranks matched
all 65,536 FP32 split values. The isolated projection was faster on
Righty and had overlapping times on Lefty. 2b8bc6b runs the packed
Q, K and V projections in the KDA target with an opt-in flag and adds
a two-row rollback gate. The initial integrated version reserves
worst-case storage for all-raw tiles. The paired full-model gate
and repeated caller suite are queued.


### Compact resident KDA weights

5cac462 allocated only the compressed Q/K/V bytes and saved
778,822,336 bytes on Lefty and 780,131,456 on Righty. Both full-model
captures matched the reference and the one-row rollback passed.
Repeated HTTP medians were 9.77530 on code and 9.65989 on math with
all eight greedy sequences intact. The same aligned speculative round
now spans 170.40 ms after the accumulated kernel, vocabulary and
overlap changes, down from 193.12 ms before those changes. Nsight Compute
could not read DRAM counters under the benchmark account on either Spark.
[Gate, caller and CUDA receipts](benchmarks/2026-12-03-spark-compact-kda/).

da28e6b alternates four- and two-row graphs on shared device state,
including a full two-row commit in a four-slot ring and partial
rollbacks. Both full paired captures matched. Its mixed prefill/decode
serving trial is running. The four-row vocabulary candidate also matched
its logits but overlapped baseline timing, so it remains a probe.
07e90eb queues a four-row exact BF16 microbenchmark and a mixed-width
gate with the compact KDA image.


### Shared-state prefill and verification widths

da28e6b passed the mixed-width gate on both Sparks and matched every
token in all eight HTTP requests. It kept the first-token time of
four-row prefill and the steadier p95 arrival gap of two-row decode.
The two-row decode medians for that build were 9.64178 and 9.54464,
with code first-token time around 3.5 seconds and math around 5.0.
[Mixed-width caller and numerical receipts](benchmarks/2026-12-03-spark-mixed-width/).

The four-row lossless BF16 isolated test at 07e90eb matched 131,072
FP32 split values per rank. Its packed timing was 0.132–0.139 ms
on Lefty and 0.151–0.186 ms on Righty. The original kernel took
about 0.165 ms and 0.193–0.206 ms respectively. The paired mixed-width
gate with compact weights is running. 80cd5d7 also queues the KDA
projection fork and joins before scratch reuse. Both variants use
frozen feature-branch commits.


### Attention projection overlap and parent replay

The mixed-width compact control at 07e90eb measured 9.75478 accepted
tok/s on code and 9.64889 on math. KDA overlap at 80cd5d7 reached
9.90167 and 9.79126. DSA overlap at efc63ef reached 9.96333 and 9.87519.
All three paired numerical gates passed and every request matched
all 160 greedy tokens. [Detailed receipts](benchmarks/2026-12-03-spark-attention-overlap/).

The native executable-inside-capture probe returned CUDA error 900 on
both Sparks. Raw child-node insertion with the capture dependency set
passed repeated reads on both. dc37385 uses this to compose native
layer kernels and inter-rank NCCL operations into one target graph per
width. A clean build has the composed numerical gate and serving
suite queued. The paired non-composed overlap control uses the same
source and options with VYBFORGE_DEVICE_STACK_REPLAY=0.


### Full target replay and branched verification

dc37385 composed both target widths with CUDA and NCCL child nodes.
The mixed gate matched all 138 tensors per rank and its rollback.
The full repeated caller benchmark had exact greedy parity at
10.07630 code and 9.97368 math. Its matched non-composed control
had exact parity at 10.10100 and 9.98752. Replay remains opt-in.
[Matched caller and CUDA trace receipts](benchmarks/2026-12-03-spark-stack-replay/).

The two-row parallel-router-product probe matched all 576 logits
per rank. Its kernel ran 0.156–0.160 ms against the 0.258–0.267 ms
staged control. 0ab91ba passed the mixed numerical gate on both
ranks and all eight greedy comparisons. Single-stream medians were
10.2005 accepted tokens/s on code and 10.0883 on math.
[Raw caller and gate receipts](benchmarks/2026-12-03-spark-router-and-tree/).

The first-depth native draft runner-up added six exact candidates
across 60 reachable rounds in each workload. The second-depth
runner-up added eight across 47 reachable rounds on code and four
across 44 on math. The diagnostics preserved both complete 160-token
greedy streams. The branch accept kernel passed five cases on each
Spark, and 51d26b9 matched every KDA branch output and 8,978,432 bytes
of state per branch against serial checkpoint execution. DSA tree
ancestry and cache commit passed the separate paired checkpoint
control from ac34f14. In 369b978 the full branched target matched
the 138 fixture tensors byte-for-byte on both ranks. A 45-layer
post-commit token and its logits also matched a fresh linear replay.
b26844c wires that path to native MTP serving behind `mtp-tree`.
The first serving run measures a confidence-gated root sibling
against the frozen greedy streams.

The first tree HTTP run at b26844c completed all eight requests and matched
every greedy token. Code and math medians were 10.186 and 10.6501 accepted
tokens/s. The tree reduced verification rounds to 60 and 58 respectively
on the shorter prompts. The wider batches produced a longer p95 gap
between caller-visible bursts. The same-width linear control is queued.
The next tree candidate, c14f136, exchanges the two local root candidates
from each rank in a single collective and is queued for the same suite.

The 68e9e96 replacement KDA beta kernel passed the exact mixed-width
gate, cutting the median five-window fixture from 203.04 to 188.00 ms per
window on Lefty. Its HTTP suite is queued. 1c1daa6 also compiles an ordered
EXL3 warp transform that stages each 32-value input strip in registers
and reconstructs its basis signs per lane. Its mixed numeric gate is queued.
[Tree HTTP and beta gate receipts](benchmarks/2026-12-03-spark-tree-http/).

The four-row linear control at b26844c matched all eight greedy streams
at 10.0925 code and 10.4819 math. The tree's incremental improvement at
equal width was about 1–2%. c14f136 combined the two rank-local root
candidates into one exchange and passed all eight greedy comparisons
at 10.2258 code and 10.6414 math.

68e9e96 also passed the full mixed-width HTTP suite at 11.0345 and
10.9058 accepted tokens/s. Both long-context traces retained greedy parity.
The separate EXL3 warp-transform fixture at 1c1daa6 matched all 138
numerical tensors per rank. Four-row fixture time was 185.23 ms with the
warp transforms and original KDA beta staging. The combined tree, beta and
warp HTTP test is queued.
[Native verifier, rank logs and reproduction commands](benchmarks/2026-12-03-spark-beta-and-warp/).

### Parallel draft block

The pinned DFlash2 draft is `incoai/GLM-5.3-Flash-DFlash2` at
`7d74cdd881ed7e32c31175984a67823127b66cfe`. Its downloaded
`model.safetensors` SHA-256 is
`8931dc522be0aa31760a7463f8d2f8044fa3e6d40be2e87aa08e9fd17bfd6683`.
The target model and exact greedy verifier remain the same. The native
implementation uses its five mean-contracted GLM residual features at
post-layer indices 5, 14, 24, 33 and 42. [Draft configuration](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2/blob/7d74cdd881ed7e32c31175984a67823127b66cfe/config.json)
and [SGLang target capture](https://github.com/sgl-project/sglang/pull/36708).

7bad1d2 adds device-resident feature capture from the target. 2f323f9
loads the real feature-projection weights and captures projection and RMS
normalization on the Vyb stream. 7a35d5c implements dynamic two-tap
convolution and noncausal draft-block attention over committed context.
The feature, actual checkpoint projection and block controls are queued.
There is no measured DFlash2 serving throughput yet.

The combined four-row tree, beta and warp configuration at 7a35d5c
completed all eight exact greedy comparisons at 11.9472 code and
12.4042 math. The longer code and math prompts reached 12.9136 and
11.4431 accepted tokens/s. The eight-row linear MTP run at 04d535b
also passed the exact target gate and all eight caller comparisons,
but its medians were 7.74485 and 8.54093. Higher physical verification
width did not pay for the serial draft steps.
[Raw paired reports and commands](benchmarks/2026-12-03-spark-combined-tree/).

Both Sparks checked the five tapped residuals against independently
downloaded target layer outputs, 16,384 real draft projection values
against direct checkpoint columns, and the convolution and noncausal
GQA block kernels. 98db2ad adds a full draft-layer reference fixture.
The initial absolute error gate failed on its wide-range synthetic
output, whose largest reference magnitude was about 23 million. The
squared relative error was 8.61e-13 on each rank. 030b5eb uses a
scale-relative maximum plus the relative squared check for this draft
diagnostic. It also connects the five native draft layers to the
single-stream target verifier, stages the pinned draft by digest,
and formats the launcher arguments one per line. The draft layer
recheck and HTTP benchmark are running from a clean build.

The native block server at 030b5eb matched 1,280 caller token IDs at
13.805 accepted tokens/s code and 13.1399 math. The first draft-layer
fixture passed the corrected scale-relative check on both Sparks.
The learned shortlist at 1bcbaf1 passed exact caller verification
at 12.9345/13.278 with the four-row target and at 10.9966/11.106
with the eight-row target. The BF16 warp-MMA draft at f96da3b also
passed and ran at 13.6493/12.9531. It remains opt-in.

The warmed trace at b47f7e8 spent 21.2 ms drafting and 175.9 ms in
the four-row target and greedy verifier. Context commit took 2.6 ms.
The largest target kernel sums were the BF16 projections, routed EXL3
matvecs and lossless KDA projections. The b45b0fa rotating KDA variant
removed the intermediate state write and passed both tree rollback gates
and both 138-tensor byte comparisons. Its caller benchmark is queued.
93ba211 adds a four-weight lossless layout probe against the same split
partial order on each rank.
[Draft, selector and per-phase receipts](benchmarks/2026-12-03-spark-dflash/).

### Ordered target projections

The reformatted launchers passed both the draft block probe and exact
tree gate. KDA recomputation reached 13.8782 and 13.1844 accepted
tokens/s on code and math. The four-weight BF16 tile passed 131,072
exact partial comparisons on both ranks and took 0.107–0.120 ms versus
0.157–0.169 ms across the 256-thread isolated runs. ad37b17 used it
in the target FFN and reached 14.1121 and 13.337 in exact caller runs.
bccea22 also applied the layout to DSA and unpacked KDA projections
and passed both complete byte comparisons and tree rollback. Its
caller suite is queued alongside the native copy and six-row trials.

The warmed four-row route inventory counted 6.146/6.108 GB of
unique expert weights and scale words on Lefty/Righty. Adding
the actual dense, KDA, DSA and vocabulary shapes gives about
14.22/14.18 GB per rank. One read at the previously measured
226.051 GB/s would consume about 63 ms per verification window,
requiring a change in weight traversal or acceptance width to
reach 100 accepted tokens/s.
[Raw target logs, calculation and reproduction](benchmarks/2026-12-03-spark-target-layout/).


### Full target layout and native draft branches

bccea22 completed the clean four-row DFlash2 serving suite on both
Sparks. Short medians rose to 14.5587 code and 13.8209 math after the
ordered K4 layout reached the unpacked KDA and DSA projections. The
longer contexts reached 13.3482 and 12.3256. The caller matched all
1,280 greedy token IDs. The integrated copy-draft experiment produced
the same outputs at 13.9117 and 13.3001 with the earlier FFN layout.
The six-row gate matched all 138 tensors on each rank and timed
197.93–207.32 ms per fixture window. Its caller suite is queued.
[Raw caller, numerical and reproduction receipts](benchmarks/2026-12-03-spark-target-layout/).

a9dacfd reuses hyperconnection weights across two rows with the
original FP64 addition order. 3213669 combines DFlash2's block
proposals with the native tree verifier. Rank-local vocabulary
runner-up candidates feed the proposal builder. A device gather
populates draft context in accepted path order. Both variants have
compiled host and PTX code and are queued for paired validation.

The archived CUDA trace on bccea22 measured 20.16 ms of drafting,
160.78–160.79 ms in the target and verifier, and 2.63–2.64 ms for
draft context commit. The target window earlier spent about 176 ms.
The larger remaining kernel sums were ordinary K4 BF16 at about
38.7 ms, routed EXL3 at 36.3–36.6 ms, and packed KDA at 17.2–17.5 ms.
The hyperconnection pair kernel matched both full numerical gates but
took 162.51–166.32 ms in the five-window fixture, versus
156.38–157.87 ms before. Its pending HTTP test was canceled at the
pair lock. The optional warp-direct EXL3 probe matched 65,536 values
on each rank, with 1.99–2.05 ms against 2.07–2.16 ms for its control.
[Updated profile and kernel receipts](benchmarks/2026-12-03-spark-target-layout/).

b2eedab shards the three previously replicated dense FFNs. The
down-projection receives its eight original FP32 splits by rank and
reduces them in checkpoint order. It removes 452,984,832 weight
bytes from each rank before accounting for exchange workspace.
00f795f adds an isolated test for four aligned activation loads
through CUDA's vector load while keeping the same scalar arithmetic.
19094ab lets two-row and four-row target graphs share the K4 layout.
Its mixed-width gate and DFlash2 two-row caller control are queued.

The fixed six-row caller suite matched all eight greedy streams, with
13.0719 code and 11.3547 math medians. Code used 47 verification rounds
per 160 tokens, versus 54 on four rows. Its cost per verification round
offset the longer accepted runs. The measured four-row configuration
remains the best on both workloads. 16acad4 uses the shared device state
and a two-row graph after first-position rejection, then tries four rows
again. It queues a mixed-width numerical gate and repeated caller suite.

The full CUDA interval accounting on the best build found recorded GPU
work covering 158.42 of 160.78 target milliseconds on Lefty, with
about 27.01 ms of accumulated overlapping GPU operations. This rules
out launch gaps as the main cost on that trace. ac83602 queues an exact
real-weight router control with interleaved shared products to reduce
the cost of the left-to-right FP64 reduction. [Detailed timings and
receipts](benchmarks/2026-12-03-spark-target-layout/).

The branch-aware DFlash2 candidate 3213669 passed the full target gate
and all eight exact greedy sequence comparisons. It measured 14.503
code and 14.0173 math on the three-trial suites, and 13.8129 and 13.2122
at the longer contexts. The four-row linear build remains fractionally
faster on short code. The ordered activation vector probe matched all
131,072 FP32 partials per rank but took 0.134–0.145 ms against
0.106–0.114 ms for the scalar-load K4 control. It stays a probe.

The dense rank split and two/four-row transitions matched all 138
captured tensors on each rank. 2818bd4 adds accepted-draft histograms
and reads rank peak memory and long-context timing in the Vyb verifier.
The updated verifier reproduced the reported baseline timings and found
58 memory snapshots and eight completed requests per rank. dac1e98
adds memory snapshots as the loader allocates layers and before it
releases its staging workspace. 31041a3 queues a K4 microbenchmark
that double-buffers weight strips with CUDA's asynchronous copies.

9eec563 uses the extra draft positions already computed by the native
eight-position draft block. If the first four draft tokens match the
actual target emissions, the next round can verify the remaining three
draft positions without rerunning the draft network. Both ranks retain
the exact target context. The host and PTX compile and the paired
caller suite is queued. [Branch, residency, and timing receipts](benchmarks/2026-12-03-spark-target-layout/).

b2eedab completed the dense FFN split control at 14.7435 code and
13.9278 math. All eight caller runs and both 138-tensor files matched
their references. Dense weights fell by 452,984,832 bytes per rank.
The dense split plus direct EXL3 warp loads also passed both full
numerical and tree rollback gates. Its caller suite is queued.

6c229de keeps KDA state panels in shared memory across each causal
verification window. Convolution prepares the states for each row,
and the fused recurrence publishes all original rollback slots before
the output projection. Device PTX and host code compiled. A clean
paired exact gate is queued. [Reproduction commands and raw
results](benchmarks/2026-12-03-spark-target-layout/).

The fixed two-row DFlash2 benchmark at 19094ab matched all eight
greedy streams and reached 12.6061 code and 12.011 math. Short
requests had 159–162 ms p95 caller gaps. At 16acad4 the adaptive
two/four-row runtime matched the complete paired numerical and caller
suites. It reached 14.5852 code and 13.7931 math, switching to narrow
mode nine times per short coding request and eight times per short
math request. The best fixed-width code and math results still come
from the dense split and proposal tree, respectively.

The interleaved exact router matched all 1,152 logits per rank with
overlapping control timing. The asynchronous BF16 strip matched
all 131,072 partials per rank and took 0.134–0.147 ms. Its
column-tiled control took 0.117–0.127 ms in those runs. Both are
isolated matrix tests. The ordinary column-tiled load also matched
all partials and improved isolated timing on Lefty. Its resident
target gate at 143d463 checks the effect in the full model.

6205f16 replaces the second draft vocabulary pass with a shared
rank-local weight traversal. Its eight-row vocabulary graph joins
four target activations and four draft lookahead activations. Target
greedy verification still decides every emitted ID. The native host
and PTX built and the caller trial is queued. [Raw paired results,
native memory reports, and exact commands](benchmarks/2026-12-03-spark-target-layout/).

The draft-only lookahead at 9eec563 matched every caller token in the
eight requests. It reused 13 draft tails per short request. That increased
target rounds from 54 to 57 on code and 57 to 62 on math. Short medians
were 14.0515 and 12.6216. The separate joint-head trial measures the
effect of sharing the vocabulary pass for the tail.

6c229de matched both 138-tensor captures, all three retained prefix
lengths and the full post-tree decode. Its five-window fixture times
were 151.43, 157.53 and 151.62 ms versus 157.87, 156.38 and 157.45 ms
for the four-row baseline. A paired caller run combines it with the
already exact dense FFN and warp-direct EXL3 changes.

The checkpoint cache on both Sparks identifies EXL3 revision
078455ffe6472f9a52fbc1139f58b9db2881b25c. The cached manifest digest
matched between ranks and all 83 mounted shards matched its expected
sizes. The expected per-shard SHA-256 values and a separate payload
verification command are archived. The latter holds the benchmark
lease so disk reads and caching occur outside any measured request.
[Checkpoints, numerical gates and caller traces](benchmarks/2026-12-03-spark-target-layout/).

2818bd4 completed the dense FFN split and direct warp-load cohort
at 14.8837 code and 14.1607 math, the best short-workload result on both
cases so far. It passed both exact numeric files, the tree rollback
gate and all 1,280 caller token comparisons. Reported peak sampled
device usage was 129,649,184,768 bytes on Lefty and 129,691,992,064
on Righty, with eight complete requests per rank. The user-facing
verifier still returns the two failed 100 tokens/s conditions.
[Raw serving and numerical receipts](benchmarks/2026-12-03-spark-target-layout/).

The saved TensorFold control configuration identifies FP8 dense
weights, DFlash policy `fnc7:0.3`, TP=2 and a server configured for
four concurrent requests. The archived reference used one request
at a time. The exact Vyb target continues to read the pinned BF16
values for its dense layers.
[Saved configuration fields](benchmarks/2026-12-03-spark-target-layout/tensorfold-reference-config.txt).

The shared target-and-draft vocabulary pass at 6205f16 matched all
eight caller streams. It measured 14.0406 code and 12.5326 math.
The extra rounds from weaker cached-tail proposals persisted, so both
lookahead variants remain experimental. The resident column-tiled BF16
variant at 143d463 matched both exact captures and tree rollback. Its
four-row fixture took 155.90–165.96 ms against 156.38–157.87 ms for the
control. The measured serving build uses the established layout.

b9423e5 and bb5af5e add paired GPU probes that compare every rollback
prefix against full FP64 state snapshots at widths four and sixteen.
2bd8908 integrates alternating update buffers for causal windows. Each
layer restores the accepted prefix in its next recurrence and keeps
one live matrix, the convolution ring, and two sets of update vectors.
At four rows that layout allocates 401,080,320 fewer recurrent-state
bytes per rank across the 34 KDA layers. The host and PTX builds passed.
The exact paired rollback gate and both isolated probes are queued.
[Reproduction commands and raw controls](benchmarks/2026-12-03-spark-target-layout/).

The combined dense split, direct warp-load and DFlash tree cohort
at 40d502d passed all eight exact caller comparisons. Short medians
were 14.8133 code and 14.3227 math. Longer-context throughput rose to
14.0556 code and 13.4404 math. The verified first alternate was used
three times per short coding request and eight times per short math
request. The linear cohort at 2818bd4 has the current short-code lead.

Outside the timing runs, both Sparks streamed all 83 mounted EXL3
shards through SHA-256. Every payload matched the pinned LFS manifest
for revision 078455ffe6472f9a52fbc1139f58b9db2881b25c. The saved files
contain the complete per-rank digest checks and caller reports.
[Checkpoint and serving receipts](benchmarks/2026-12-03-spark-target-layout/).

The 40d502d cohort combining on-chip KDA panels, dense shards and
direct EXL3 warp loads reached short medians of 15.2526 code and
14.4724 math. It matched all 1,280 caller token IDs, both 138-tensor
captures and all three rollback lengths. Short-code first-token
latency was 2.245–2.278 s and p95 token gaps were 196–199 ms.
The best exact short-workload result uses this build on both ranks.

The compact KDA path at 2bd8908 matched both full numerical files and
all three retained prefix lengths. The four-row fixture took
151.68–156.83 ms. The four- and sixteen-row isolated commit probes
matched 65,536 FP64 cells for every retained prefix on both Sparks.
The sixteen-row record used 196,608 bytes for that fixture, compared
with 8,388,608 bytes of candidate state snapshots.

Paired reconstruction of losslessly packed BF16 weights matched
131,072 partials on each rank. Its 0.133–0.163 ms trial times compare
with 0.147–0.181 ms for the original unpack. f1681f0 also extends the
stack, rank-local routing, BF16 projections and vocabulary projection
to a sixteen-row target window with compact KDA state. The native
host and PTX built. A clean paired gate and real suffix-lookup CLI
generation run are queued. [Raw throughput, memory and exact
numerical receipts](benchmarks/2026-12-03-spark-target-layout/).

The warmed best-build trace measured 154.66 ms in target and verifier,
20.0 ms drafting and 2.61–2.63 ms committing draft context. On-chip KDA
recurrence accounted for 5.43–5.71 ms of kernel time, down from 8.49–8.81
ms in the earlier aligned trace. K4 BF16 and routed EXL3 still accounted
for about 35.7 ms and 34.4 ms of overlapping kernel time respectively.

The standalone sixteen-row routing gate checked 64 owned assignments
on each Spark, across 62 groups on Lefty and 63 on Righty. The first
full sixteen-row launcher attempt hit its earlier two/four-row guard.
8930d17 extended the guard, and b06d4cb admitted width sixteen in the
packed KDA loader. The corrected full gate uses a fresh artifact tag.
The 15.25/14.47 build has a self-contained replay command that uses the
archived greedy traces and SHA-256 of the numerical captures.
[Raw profile and reproduction](benchmarks/2026-12-03-spark-target-layout/).

### Sixteen-row target verification and packed BF16 end-to-end trial

The sixteen-row target at b06d4cb completed the full 45-layer gate,
retained a four-row prefix, and matched the next target output. Each
rank's 138-tensor file matched the pinned reference byte for byte.
The three target windows took 503.79, 505.50, and 507.94 ms. Even
emitting all sixteen possible output tokens per window would yield
31.76 tokens/s at the fastest measured time, before drafting. This
bound applies to the current verifier and fixture. Instrumentation at
9326569 captures a live lookup window with CUDA events attributable to
both ranks. The next comparison is the distribution of time among
routed, dense, state, and collective GPU operations at four and
sixteen rows.

The lossless BF16 packed-pair option at 8930d17 matched both numerical
files, both ranks finished all eight requests, and every caller token
matched the pinned greedy sequences. It measured 15.1659 code and
14.3827 math accepted tokens/s, below the existing 15.2526 and 14.4724
medians. Keep the option off in the fastest configuration. The longer
code and math requests measured 13.9157 and 12.8068 tokens/s. Sampled
peak device use was 129,907,843,072 bytes on Lefty and 129,799,794,688
on Righty. See the target-layout benchmark directory for the per-run
JSON traces, release report, exact numerical SHA256s and shell commands.

The sixteen-row live lookup at b06d4cb matched the first 40 frozen
code tokens. It emitted 40 tokens in 37 verification rounds after the
initial token, accepting two of 18 proposals. The short diagnostic
measured 2.1144 tokens/s over 24 tokens after the first 16, with TTFT
3.337 s. The release verifier correctly rejected the run length for
throughput reporting. The native replay across the four full-length
greedy traces found only 1.074, 1.293, 1.336, and 1.262 emitted tokens
per width-sixteen pass on code, math, longer code, and longer math.
Leave this suffix lookup wide mode as a verification diagnostic.

The profiled fourth live round at 9326569 had no matching suffix and
emitted one token. The full padded verifier took 479.0 ms. Routed EXL3
summed GPU time was 145.8–147.5 ms, K4 BF16 projections 86.7–91.2 ms,
and time outside recorded GPU intervals 3.8–3.9 ms. The collective work
overlaps other GPU work in the same window. These are operation sums,
so they cannot be added to obtain elapsed wall time. The kernel at
8765c53 batches multiple consecutive chunks of a singleton expert's
ordered reduction before each barrier. The paired real-weight
comparison uses direct warp loads as its control.

The separate BF16 scheduling probe at fe45676 assigned four row
groups to each 64-column grid tile and matched 524,288 FP32 split
values on each Spark. The candidate ranged from 0.202 to 0.241 ms on
Lefty and 0.198 to 0.200 ms on Righty. Controls ranged from 0.227 to
0.276 ms and from 0.233 to 0.246 ms. The probe duplicated the existing
eight activation rows to exercise all sixteen physical rows. Mode
labels identify the control and candidate because both log lines
carry the candidate's tile width. Keep it as an isolated probe until
wide target scheduling can avoid mostly padded windows.

The published paired reproducer ran again from the frozen source. Both
138-tensor numerical files matched and all eight HTTP requests matched
all 160 greedy tokens. Over three runs per short workload with 144
measured tokens each, the medians were 15.1213 code and 14.3756 math
accepted tokens/s. Longer code and math measured 13.8608 and 12.7569.
The tool exited 2 because both short medians were below 100. Per-run
TTFT, p50/p95, memory peaks and raw receipts are in the reproduction
directories.

The DFlash K4 load and split-K schedule at 20e16b4 produced all 32,768
identical layer outputs on both Sparks after a three-row context
append. The full native profile and HTTP test are running. The
singleton routed reduction at 8765c53 matched the four-row expert
output in the paired real-checkpoint probe, with timings overlapping
the direct warp-load control around 2.0–2.1 ms. Keep it opt-in.

c428edf captures eight- and four-row causal target graphs on the
same resident weights, rotating KDA state, and DSA cache. Its mixed
width gate alternates windows, retaining both complete and partial
prefixes across graph widths. The adaptive DFlash trial starts with
four target rows and three draft logits, switches to eight rows
after two full narrow windows, and keeps eight only when at least
six rows in the last wide window were verified.

The mixed eight/four gate at c428edf finished on both ranks. Its
138-tensor files matched the pinned reference byte for byte, including
after a full four-row commit, a full eight-row commit, and partial
prefixes of three and one rows. Standalone eight-row target windows
took 237–242 ms on each rank. The live adaptive run at e4f4f34 is
using that configuration with compact KDA rollback.

Ordered K4 draft projections at 20e16b4 preserved all eight caller
sequences. The short medians were 15.0849 code and 14.3241 math, with
13.8183 and 12.7467 on the longer prompts. The warmed trace measured
23.84–23.85 ms drafting and 1.96–2.29 ms committing context. The
ordinary draft control measured about 20 ms and 2.6 ms. Leave draft
K4 opt-in.

Both Sparks report NVIDIA kernel 6.17.0-1014-nvidia, driver 580.142
and NCCL 2.31.2. The native exchange probe at 116c26d compares
ordinary in-place AllGather, the zero-CTA policy, and registered
two-rank puts with stream-ordered receive signals. It uses the same
RoCE interfaces as the target and checks each received word on both
ranks with the installed NCCL.

The saved FP8 TensorFold control spent 63.66 ms per decode round on
code and 60.05 ms on math by its own timers, at 3.058 and 2.565
outputs per round. Those acceptance rates are close to the native
four-row path. Round latency accounts for most of the throughput
gap in the saved comparison. The next control runs the installed
image with BF16 dense weights and KV cache, serial KDA, the same pinned
target checkpoint, and a single stream at 512 context. It uses the
reference installation's own cached draft revision and server clock.

Adaptive eight/four serving at e4f4f34 matched all 1,280 greedy token
IDs. It chose nine wide windows for each short request. The medians
were 14.3312 on code and 14.1788 on math, with TTFT 1.937–1.947 s and
2.676–2.708 s. The shorter TTFT came with slower steady output and
larger decode bursts than the best four-row path.

The frozen TensorFold image measured 39.0949 code and 38.4764 math
tokens/s at its server decode clock on the fresh prompts. The two
repeats per workload reused cached prompt state and preserved the same
output hashes. Dense and KV storage were set to BF16, KDA chunking
off, context 512, and the target read the exact same checkpoint mount.
Its decode counters showed 76.63 ms code and 74.35 ms math in the
target forward per round, with 3.39 and 3.10 ms in its draft stage.
The image uses quantized weights in the DFlash draft and a different
cached draft revision. Its arithmetic and clock are distinct from
the native output and CUDA trace checks. At 309e219, VybForge shards
the draft MLP gate, up and down projections by output column. It
keeps the original ordered dot products and rejoins projection results
between the independently computed halves.

The NCCL control at 116c26d checked four message sizes bit-for-bit
on both Sparks. With registered windows and the zero-CTA policy,
the 32 KiB means had medians of about 32.5 us per rank, compared with
41.7–42.0 us for ordinary AllGather. The registered 128 KiB and
512 KiB exchanges were slower. The installed communicator returned
NCCL invalid usage for host one-sided RMA on both ranks. Preserve the
ordinary collective pending a candidate that improves full decode.

Live margin tracing at 0e22bdb matched all eight frozen greedy
streams. The smaller of the first two draft top-logit gaps had AUC
0.750 for short code and 0.921 for short math as a discriminator of
rounds that emit more than two tokens. A 0.5 gap cutoff on the first
draft alone would have selected three such short-output code rounds
with one lost longer opportunity, and seven short-output math rounds
with two lost longer opportunities. Actual serving with width chosen
from the live gap is a distinct experiment.

The pinned LLVM 18 compiler aborted while lowering shuffles after
receiving the unsupported sm_121 target. Vyb compiler fix ce038f18
checks the target registry before lowering, exits normally with a
diagnostic on unsupported input, and still emits PTX for sm_86 and
honors the CLI override of VYB_KERNEL_GPU. VybForge b0692f5 stages
portable Vyb PTX and uses the Spark's assembler to load GB10 images
explicitly. Both rank assemblers produced the same CUBIN manifest.

The preassembled GB10 path at b0692f5 matched both 138-tensor files
and all 1,280 caller tokens. It reached 15.0612 code and 14.2900 math
accepted tokens/s. The ordinary JIT path remains the fastest measured
configuration. The assembler manifests were identical for both ranks,
and the binaries came from the same Vyb PTX.

The native TP draft at 309e219 matched all 32,768 isolated layer
outputs on each Spark with a three-token retained context. Its warm
draft phase took 17.41 ms on both ranks, versus 20.0 ms for the
replicated control. The two all-gathers per draft layer and the
row joins are included in that timing. The HTTP trial is in the pair
queue. A separate trial at 4775ece compares the older DFlash2
checkpoint used by the reference stack, using the full BF16 draft
weights and the unchanged Vyb target.

The batched DSA implementation at 1bb1b80 appends candidate cache
rows together and runs the mask, absorbed query, attention mix and
value projection across the causal window. Each row has a separate
cursor and scratch region. Both full 45-layer captures matched byte
for byte, including the mixed tree gate and rollback. Four-row
verification took 142.95–152.15 ms, compared with 153.83–154.76 ms
in the preceding full fixture. The separate a043f09 probe also reuses
packed BF16 coefficients across four query rows, and evaluates
softmax exponentials in parallel while keeping the sum in causal
order. Its gate and serving checks use the same frozen fixture.

The sharded DFlash MLP at 309e219 completed all eight paired HTTP
requests and matched every emitted token. Median throughput was
14.9502 code and 14.2730 math, with 14.0283 and 12.9125 tokens/s on
the longer prompts. Keep it available as a measured variant.

The independent TensorFold BF16 control diverged from native greedy
on both fresh fixed prompts. Code shared 184 text characters and
math shared 144. The response token digests differed. This control
measures an alternative implementation of the same named target.
Native greedy and native speculative outputs are compared directly
at the token-ID level for every acceptance request.

Nsight interval accounting confirms 13.115 ms on Lefty and
11.150 ms on Righty of exclusive NCCL work during the warmed
four-row target window. The apparent GPU overlap in the earlier
aggregate report came from computation. Vyb 04bd6af6 adds an
explicit device L2 prefetch intrinsic and emits verified PTX.
VybForge 449add6 tests a separate stream prefetching the start of
the next attention projection during the FFN all-gather. The
default path and target arithmetic are unchanged. The opt-in
full numerical and HTTP trials are queued.

The first live confidence-directed decode at 021874a hit a GPU
null-write fault on both ranks. The target-only gate had passed.
The draft loader put narrow verifier parameters inside the margin
allocation and overwrote pinned input before its async upload was
known complete. VybForge 8bdac90 reserves disjoint device and
pinned-host parameter ranges. The same full serving test is queued
from the corrected commit under a fresh artifact tag.

### Paired batched DSA serving result

The clean 1bb1b805956cd47847eb1c46549c2e6915134304 trial finished all
eight requests on both Sparks and matched 1,280 native greedy token
IDs. Repeating each short workload three times gave 16.0018 code and
15.3289 math accepted tokens/s. The longer prompts reached 15.1451 code
and 13.9847 math. Each request timed 144 of 160 emitted tokens. Code
TTFT ranged from 2.207 to 2.224 s, and math TTFT ranged from 3.126
to 3.140 s. Short p95 decode latencies were 185–186 ms for code
and 188 ms for math. Peak sampled device use was 129,869,746,176
bytes on Lefty and 129,530,634,240 bytes on Righty. See
doc/benchmarks/2026-12-03-spark-target-layout/dsa-batch-http for
raw logs, the source commit and every token receipt.

VybForge 62b896b adds a native four-bit panel format solely for
the draft MLP projections. The separately loaded 45-layer target
retains the frozen checkpoint and numerical path. The full paired
suite will measure proposal acceptance and timing together.

### Wider verification and draft acceptance

Live route traffic at 7141e1e recorded 7,433,048,064 unique routed
weight bytes on Lefty and 7,508,766,720 on Righty for the fourth
16-row lookup verification round. The two ranks saw 589 and 595
groups, of which 343 and 323 belonged to one row. The largest group
contained 15 rows. The fixed 40-token diagnostic completed exactly,
accepting 2 of 18 proposals across 37 windows. This observed
window includes padded rows. Its route bytes alone imply 33 ms per
rank at the measured streaming rate before attention, projections,
collectives and draft work.

DSA panels at a043f09 matched all 138 tensors on both ranks and
the tree rollback. Three four-row verification trials took
147.855, 142.458 and 145.155 ms. The separate 449add6 prefetch
trials were also byte-exact and took 151.106, 145.422 and 152.280 ms.
The repeated serving measurements determine whether either is
worth retaining on the fast path.

Vyb 1f65aa05 rejects a native call with the wrong number of arguments
before JIT execution or object emission. The draft MLP work
encountered a call with an omitted argument that passed semantic
analysis and previously let the compiler emit an incomplete object.
The regression now exits with a diagnostic and leaves no object.

VybForge 6c6a258 builds a native DSpark block and distributed
Markov head from the published Flash draft
RedHatAI/GLM-5.3-Flash-speculator.dspark-preview at
738c283a7e860d7dafce5785161466bc556e5cae. Its 5,078,630,866-byte
safetensors image verified against the published SHA-256 on Godzilla.
The loader uses six target taps and separate 64-head causal draft
attention. The first paired attempt uses only the proposal prefix
that fits the pre-existing exact verification window. The checkpoint
staging script compares both full draft vocabulary tensors with
the target before sharing their GPU storage. No acceptance rate or
speed is established yet.
[Checkpoint and format](https://huggingface.co/RedHatAI/GLM-5.3-Flash-speculator.dspark-preview/tree/738c283a7e860d7dafce5785161466bc556e5cae)


The DSA panels at a043f09dc8ce1cb2efb89a020e0109083af54c1b matched
the two full 45-layer reference captures and all 1,280 emitted
IDs. Code medians were 16.4590 accepted tokens/s and math medians
were 15.8224, from three 144-token measured runs per workload.
Extended contexts reached 15.7653 and 14.5381. Code TTFT ranged
from 2.165 to 2.168 s, and math TTFT ranged from 3.029 to 3.039 s.
Short p95 decode latencies were 184–187 ms for code and 182–187 ms
for math. Peak sampled device memory was 129,549,729,792 bytes on
Lefty and 129,783,205,888 bytes on Righty. The new best matched the
frozen greedy sequences for each repeated run.
[Per-run, gate and reproduction receipts](benchmarks/2026-12-03-spark-target-layout/)

The earlier DFlash2 checkpoint bf582e4eacc1810f76656d1811693ff6c6737d2a
completed all eight requests and preserved all 1,280 native greedy IDs.
The matched configuration averaged 56 code and 57 math verification
rounds per short request. The original 7d74 checkpoint used 54 and 57.
The earlier draft reached medians of 14.7707 code and 14.3042 math
accepted tokens/s, with 14.1135 and 11.8675 on extended contexts.
Keep the original DFlash2 checkpoint for the baseline.
[Paired response receipts](benchmarks/2026-12-03-spark-target-layout/reference-draft-http/)

The kernel timeline now assigns exclusive time by operation name as
well as intervals shared with other operations. In the prior W4
trace, 6.0 ms of each rank's KDA beta product overlapped other
work, leaving less than 0.7 ms exclusive. Routed EXL3 carried
34.272 and 34.614 ms of exclusive time, and hyperconnection
projection carried 11.588 and 11.638 ms. Many of the ordinary
BF16 projections already overlapped other kernels. These
measurements favor improving the verifier window and reducing
weight traffic over another isolated KDA beta rewrite.
[Per-kernel overlap accounting](benchmarks/2026-12-03-spark-target-layout/best-profile/exclusive.txt)

The repaired live confidence verifier at 8bdac90 passed both
45-layer mixed-width numerical captures and the full repeat suite.
All eight requests completed on each Spark and all 1,280 outputs
matched the native greedy baseline. It reached 15.1803 code and
14.5719 math accepted tokens/s. The code run used five narrow
windows out of 55. Keep the confidence selector opt-in. The
batch-width choice is measured independently of the faster DSA
panel result.
[Fixed gate and HTTP receipts](benchmarks/2026-12-03-spark-target-layout/draft-confidence-fixed-http/)

The 449add6 attention L2 prefetch was byte-exact on both
45-layer rank captures and matched all 1,280 caller token IDs.
The paired medians were 15.1054 code and 14.3312 math accepted
tokens/s. The host and GPU both completed every request. The
prefetch ran on the forked stream during the exchange, and
its integrated result did not improve the matched pre-panel
baseline. Keep it off in the verified performance variant.
[Rank captures and HTTP receipts](benchmarks/2026-12-03-spark-target-layout/attention-prefetch-http/)


The recovery audit found four completed HTTP trials. All eight
160-token sequences in each trial matched greedy. The activation
precast vocabulary head measured 16.5708 code and 15.8416 math,
with 15.6965 and 14.4724 on longer prompts. The clean DSA panel
reproduction measured 16.3990 code and 15.7257 math. The Q4
DFlash draft measured 8.36528 and 8.34347. Native DSpark with
its Q4 draft MLP measured 10.0237 and 8.62069. DSpark reused
the target vocabulary tensors after comparing both full tensor
SHA-256 values on each Spark.

At ac42593, DSpark defaults to BF16 with rank-local MLP shards
for the next measured run, and the opt-in Q4 kernel uses native
FP32 loads to keep its draft arithmetic at the intended width.
The BF16 DSpark trial enables DSA panels. An independent run
tests corrected Q4 with the original frozen DFlash2 checkpoint.
The vocabulary precast and DSA panels are also queued together.

The BF16 DSpark four-row gate completed both bytewise comparisons
before the runner was edited in place. The edit invalidated Bash's
position in the running script, so the first serving phase never
started. The resumed run uses an immutable script from ac42593 and
checks the existing numerical files again before starting HTTP.
The eight-row trial uses the mixed-width gate and a separate run ID.

The previous Q4 draft PTX contained 42 instructions referring to
FP64. The rebuilt module contains zero. The profiled DSA panel
window on Lefty used 147.778 ms for the target and verifier, with
34.901 ms exclusive routed EXL3 work, 12.001 ms exclusive
hyperconnection projection, and 10.972 ms exclusive NCCL. The
new aa89add probe keeps each hyperconnection balance cell in a
register and preserves the ordered FP64 sums via warp shuffles.
The exact gate is queued for that kernel.

The completed BF16 DSpark four-row suite at ac42593 matched both
numerical captures and all 1,280 generated IDs. It measured
14.6327 code and 13.3730 math accepted tokens/s. The four-row
draft reached full acceptance in 21 of 61 code windows and 18 of
68 math windows in the short runs. The eight-row target gate
matched both numerical files at 226.860–231.744 ms per
verification. At that measured target cost, even eight emitted
tokens per window allow about 35.3 tok/s before draft and
synchronization overhead. This bound describes the current
eight-row implementation.

The corrected Q4 DFlash draft at ac42593 emitted 15.7154 code
and 15.6573 math tokens/s. All 1,280 IDs were exact. The old
Q4 medians were 8.36528 and 8.34347. The integer-dot draft
variant at 5a9295f uses native FP32 activation reads and signed
DP4A with per-group activation scales. The target verifier
uses the same files and arithmetic.

The aa89add hyperconnection warp variant passed both 138-tensor
captures and the rollback and tree gates. Its warmed four-row
fixture measured 138.076–144.312 ms versus 142.458–147.855 ms
with the DSA-panel baseline. The isolated column-pair variant
measured 147.916–156.614 ms. The warp variant is running the
HTTP suite with DSA panels and vocabulary pre-casting.


The combined DSA panel and vocabulary activation path at
ac42593dcb84cbb5900b501266d2b410f8c0f0a3 reached 16.8697 code and
16.1489 math accepted tokens/s. Extended prompts reached 16.1020
and 14.9115. Both numerical files passed bytewise comparison and
all eight 160-token streams matched native greedy. Peak sampled
device use was 129,783,021,568 bytes on Lefty and 129,651,363,840
bytes on Righty. The reproducible verifier has a vocab-panel
variant pinned to this source.
[Combined serving and numerical receipts](benchmarks/2026-12-03-spark-target-layout/)

The BF16 DSpark eight-row trial completed all eight requests
on each Spark and matched all 1,280 native greedy tokens. The
medians were 10.3441 code and 9.35673 math, with 11.4906 and
8.73204 on the extended contexts. Short code accepted 104
proposals across 55 windows, compared with 98 across 61 in the
four-row BF16 trial. The extra accepted proposals did not
compensate for the wider target pass. The fast path still uses
the four-row DFlash2 verifier.

Commit 04770d0 pipelines the direct warp load in the routed
EXL3 kernel. A warp issues the two packed loads for the next
strip before decoding the current strip. The checksum gate and
paired serving suite use the same layer shapes and reduction
order. Offline PTX assembly used 40 registers and 18,496 bytes
of shared memory per block for both warp kernels, with no spills.


The Q4 draft combined with the exact DSA panel and the pre-cast
vocabulary projection passed all eight greedy streams at ac42593.
Its medians were 16.5746 code and 16.4797 math. The short code
requests used 56 verification rounds versus 54 with the BF16
draft, and short math used 54 versus 57. The frozen verifier
offers both settings. The combined Q4 run reuses the numerical
gate from the same target configuration and same source commit.


The aa89add4db2a9c886b01c7817975d03821839635 serving run combined
warp-register hyperconnection balancing, DSA panels, and FP32
vocabulary staging. Both ranks completed all eight requests and
all 1,280 emitted IDs matched. Its three-run medians were 16.9912
code and 16.2914 math accepted tokens/s. Extended context reached
16.1308 and 14.9782. Short p95 decode gaps were 174–175 ms on
code and 175–178 ms on math. The highest sampled device use was
129,872,855,040 bytes on Lefty and 129,872,814,080 bytes on Righty.
[Paired warp balance serving receipts](benchmarks/2026-12-03-spark-target-layout/vocab-panel-hc-warp-http/)

The four-row tree trial at ac42593 used the DSA panels and
pre-cast vocabulary projection. Its paired short medians were
15.1691 code and 14.6252 math, and all 1,280 emitted IDs
matched greedy. The original linear verifier remained faster
on the frozen suite.

The exact packed trellis window prototype in 3b7b4ad uses
32-bit words for the bit operations. The emitted fused EXL3
module contains 75 64-bit right shifts, down from 141 in the
preceding build. The paired numerical and serving tests are
queued. A separate Vyb compiler experiment exposes LLVM's
funnel-shift instruction for the same two-word bit window.

The routed EXL3 warp-load pipeline at 04770d0 matched all
138 captured tensors on each Spark, the three prefix rollbacks,
and all 45 tree commit layers. Its four-row fixture took
137.704–139.784 ms. The matched DSA panel and vocabulary gate
took 143.797–149.457 ms. The paired caller benchmark is queued.

Vyb aa87b454 adds a native packed-word funnel shift. The kernel
fixture emits one PTX shf.r.wrap.b32 and passes ptxas. The
Godzilla binary used by the experiment has SHA-256
f55f985664f9da7887c0e5784923497b5ea5290ce7a0ebfca93749b76657a87c.
VybForge 49031b931487a445a24c2ef75e6b59e3c590b94e on
codex/spark-exl3-funnel uses that instruction in the same routed
trellis decoder. The experimental branch leaves the portable
kernel available to the pinned compiler used for other runs.

The causal DSpark draft at 7b55a8f processed four query rows
for the four-row verifier. Its acceptance histograms matched
the eight-query-row BF16 control across all eight requests.
Both 45-layer numerical files and all 1,280 emitted IDs passed.
Medians were 14.6030 code and 13.3506 math, compared with
14.6327 and 13.3730 before shortening the draft. This isolates
query-row work as a small part of that BF16 draft's cost.

The DP4A draft at 5a9295f preserved both numerical files and
all eight native greedy sequences. On the same DSA batch
configuration as the FP32 Q4 variant, medians increased from
15.7154 to 15.9169 on code and 15.6573 to 15.8120 on math.
Verification round and acceptance counts matched on the short
and extended workloads. The faster target combination with
DSA panels, vocabulary activation staging and warp
hyperconnection balance is queued from the same source.


The routed strip pipeline at 04770d0 completed the frozen native
HTTP suite on Lefty and Righty. It reached 17.3473 code and 16.6186
math accepted tokens/s, with 16.5157 and 15.2964 on the extended
contexts. All 1,280 caller token IDs matched native greedy. The
short workloads measured 144 tokens per run with three runs each.
Short p95 token gaps were 172–173 ms, and the highest sampled
device use was 129,095,020,544 bytes on Lefty and 129,905,954,816
bytes on Righty. The reproducer accepts `vocab-panel-exl-pipeline`.
[Pipeline caller and numerical receipts](benchmarks/2026-12-03-spark-target-layout/vocab-panel-exl-pipeline-http/).

The portable 32-bit trellis decoder at 3b7b4ad passed both
45-layer byte comparisons, all prefix checks and the complete
tree commit. Its four-row fixture took 143.989–150.358 ms, close
to the previous direct-warp control's 143.797–149.457 ms. The
serving test is running. The vector-load variant at c8f06be
passes ptxas and emits two aligned 128-bit activation loads per
eight-term routed dot without altering the arithmetic order.
Its paired numerical gate is queued.


The funnel-shift kernel at 49031b9 passed both 45-layer byte
comparisons, all retained prefixes, and the tree commit.
The four-row fixture took 142.195–148.118 ms. This overlaps the
portable 32-bit and direct-warp results. The paired HTTP runs
will quantify the compiler change on caller throughput.

The native verifier at 857cf7f reports positive caller gaps
alongside the original p50 and p95. The raw timestamps reproduce
the new statistics for all eight routed-pipeline trials. Short
code p50 positive gaps were 164–165 ms and p95 positive gaps
174–178 ms. Short math measured 165–167 ms and 176–177 ms.
The caller resolution is one millisecond. Multiple token frames
can share a timestamp, which is why the original p50 is zero.

Vyb 3685ee7b exposes an explicit evict-first global word load.
Its pinned test compiler is `/tmp/vybforge-vyb-stream-bin/vyb`
with SHA-256
`cc216acca170b7ca0ea08fffd53b25127cf70777def81ee466f01f74744dbaed`.
The GPU fixture emits `ld.global.cs.u32` and passes ptxas.
VybForge 32f1751 on `codex/spark-exl3-stream` uses it for the
four loads in the pipelined routed weight stripe. It uses the
same Vyb packed decoder and FP32 partials as the 04770d0
control. Both the clean paired gate and benchmark are queued.

The experiment at 063afde stores the shared expert's two
4096-input BF16 projections in the existing lossless exponent
format. The stored per-rank gate and up shrink when enough tiles
use packed exponents, and each exception keeps its original
BF16 words. The new path is opt-in with
`VYBFORGE_DEVICE_SHARED_PACKED=1` on the rank-sharded K4
configuration. The host serving build passes. The full paired
gate and serving benchmark at the same EXL3 configuration as
the vector activation load control are queued.

The portable 32-bit EXL3 serving test at 3b7b4ad matched all
1,280 caller token IDs and completed eight requests on each rank.
Its short medians were 16.8559 code and 16.1381 math, close to
the matching 64-bit-window control at 16.8697 and 16.1489.
The routed strip pipeline remains the faster measured change.


The aligned EXL3 activation loads at c8f06be matched the
45-layer byte captures, the three rollbacks and the tree
commit on each rank. The four-row fixture took
143.764–146.614 ms, within the range of the 32-bit decoder
control. The caller run is queued behind the exact gate
experiments.

The evict-first load build at 32f1751 passed both 45-layer
byte captures, the three rollbacks and the complete tree
commit. The four-row fixture ranged from 135.510 to 141.647 ms,
overlapping the streaming pipeline control’s 137.704–139.784 ms.

The Vyb funnel-shift build at 49031b9 passed all 1,280
caller comparisons, with 16.8500 code and 16.1056 math median
accepted tokens/s. On this configuration the single PTX shift
did not improve caller throughput over the portable two-word
window. Keep it on the compiler experiment branch.


The integer-dot draft on the DSA panel, vocabulary staging
and warp hyperconnection target at 5a9295f reached 17.0900 code
and 16.9992 math accepted tokens/s. The longer code and math
runs reached 17.2848 and 15.6284. Both 45-layer captures passed
and all 1,280 caller token IDs matched native greedy.
The clean reproducer supports `vocab-panel-hc-dot4a`. The
additional trial uses the routed strip pipeline with this
integer-dot draft at 04770d0.
[Integer-dot native serving and numerical receipts](benchmarks/2026-12-03-spark-target-layout/vocab-panel-hc-dot4a-http/).

The checked-in padded-route prototype at 552ff7c accepts a
device-resident causal row count for the sixteen-row lookup
verifier. The expert grouper clears the full physical slot
array, gathers only valid rows in the active prefix, and
leaves the target's original reduction order intact. The
host binary and GPU PTX build. Validation covers retained
prefixes of one, nine, fifteen and sixteen on both ranks and
an end-to-end comparison with the frozen greedy output.

The packed shared-expert input projections at 063afde matched
both 45-layer byte captures, all three retained prefixes and
the complete tree commit. Its four-row windows took
142.344–152.600 ms. The corresponding uncompressed vector-load
control ranged from 143.764 to 146.614 ms. The paired serving
run is queued.

The c8f06be aligned-activation build matched all 1,280 caller
tokens and completed all requests on each rank. Short medians
were 16.9771 code and 16.3080 math, up from the portable decoder
control at 16.8559 and 16.1381. Extended medians were 16.2565
and 14.9860. The packed shared weight candidate uses the same
EXL3 activation kernel for its comparison.


The evict-first EXL3 pipeline at 32f1751 reached 17.5695 code
and 16.7910 math accepted tokens/s. Both 45-layer captures
were byte-identical and all 1,280 emitted IDs matched.
The extended workloads reached 16.7073 and 15.4308.
The corresponding unhinted pipeline measured 17.3473 and
16.6186. This is a caller improvement of 1.28% and 1.04%
for the tested suite. Sampled peak device use reached
129,009,143,808 bytes on Lefty and 129,734,385,664 on Righty.
[Evict-first paired serving receipts](benchmarks/2026-12-03-spark-target-layout/vocab-panel-exl-stream-http/).

The clean Godzilla reproducer rebuilt 04770d0 in a detached
worktree and confirmed both pinned numerical SHA-256 digests
before serving. Its eight requests matched all 1,280 greedy
tokens and yielded 17.3913 code and 16.5498 math medians
against the prior 17.3473 and 16.6186. Extended throughput was
16.5441 and 15.3191. Both ranks completed all requests and the
release verifier returned 2 for the two unmet throughput gates.
[Independent serving receipts](benchmarks/2026-12-03-spark-target-layout/vocab-panel-exl-pipeline-repeat-http/).


The routed strip pipeline with warp-register hyperconnections
at 04770d0 reached 17.5996 code and 16.8520 math median accepted
tokens/s. The extended workloads reached 16.7930 and 15.4905.
Both 45-layer numeric captures and all 1,280 caller tokens
matched. The four-row paired fixture took 134.101–138.781 ms.
The short-code median narrowly leads the evict-first trial
at 17.5695. The clean reproducer accepts
`vocab-panel-exl-pipeline-hc-warp`.
[Combined paired serving receipts](benchmarks/2026-12-03-spark-target-layout/vocab-panel-exl-pipeline-hc-warp-http/).


The wide route fixture at 552ff7c checked active prefixes of
one, nine, fifteen and sixteen on Lefty and Righty with the
correct rank-local table on each node. One active row assigned
four experts per rank, down from 64 assignments when all
sixteen rows were active. All live assignments matched and
all padded routing entries were cleared. The same source
passed both full 45-layer captures and retained-prefix
rollback at width sixteen. The autoregressive lookup run
will compare the checkpoint outputs with the native greedy
trace while pruning actual padded rows.
[Paired routing fixture](benchmarks/2026-12-03-spark-target-layout/route-prefix/).

The Lablup agentic DFlash2 checkpoint is an independent
draft acceptance experiment. Its pinned revision is
`4d4e6faa8c02a378921d2a819f9c222e12e6fc4f`.
The downloaded 2,342,169,824-byte safetensors file matched
`ad025341c4ee1fc297b9f2bb95351c7ef5727d1232696b3e26c671d0faabc2a1`.
All 81 tensor names, dtypes and dimensions matched the Inco
baseline's manifest. The five target taps and trained block
width match the native DFlash implementation. Staging and
the frozen four-row caller suite are queued. The verifier
continues to use the same target weights and native greedy
receipts.
[Lablup model card](https://huggingface.co/lablup/GLM-5.3-Flash-DFlash2-Agentic)

The lossless shared-expert candidate at 063afde matched
all 1,280 caller tokens, with 16.8638 code and 16.1399 math
medians. The matched unpacked vector-load control reached
16.9771 and 16.3080. Keep the packed representation opt-in.
The sampled device peaks were 129,885,315,072 bytes on Lefty
and 129,659,871,232 bytes on Righty. This serving run showed
no device-wide peak reduction.


The active sixteen-row lookup path at 552ff7c emitted all 40
greedy token IDs correctly in its paired CLI diagnostic.
The 24 timed tokens after warmup reached 3.0777 tokens/s,
compared with the earlier unpruned fixture's 2.1144.
Both runs used the frozen code prompt. The candidate also
contains the verified portable EXL3 vector loads, so the
comparison includes those changes. This diagnostic is below
the native DFlash serving result and is shorter than the
acceptance workload.
[Pruned sixteen-row caller receipts](benchmarks/2026-12-03-spark-target-layout/sixteen-prefix-cli/).

The evict-first EXL3 trace at 32f1751 profiled the fourth
live code verification round. Drafting took 16.84–16.86 ms.
Target and verifier took 136.74–136.75 ms, followed by
2.63–2.66 ms of context commit. Exclusive routed EXL3
cost 29.74–29.79 ms. Exclusive K4 BF16 projection was
16.98–17.12 ms, hyperconnection projection 11.52–11.54 ms,
and NCCL 9.21–10.51 ms. NCCL intervals had no recorded
kernel overlap in this round. Target elapsed time outside
recorded GPU work was 2.31–2.58 ms. The profiler receipts
retain per-rank exclusive, overlapping and collective
intervals.
[Paired CUDA trace accounting](benchmarks/2026-12-03-spark-target-layout/exl-stream-profile/).

The split shared-expert exchange at 7be7f11 starts a
down-projection all-gather on the shared stream as soon as
its four partials are available. A second gather waits for
routed output. The unpack kernel keeps rank order and the
original per-split accumulation in FP32. Both the host and
PTX builds passed. Its paired gate and performance test
will check whether the added collective call is offset by
the inferred overlap.


The strip pipeline and warp-register hyperconnections with
integer-dot drafting at 04770d0 attained 17.5417 code and
17.4250 math median accepted tokens/s. Longer code reached
17.7362 and longer math 16.0321. Both captures matched byte
for byte and all 1,280 caller IDs matched. The highest
sampled device use was 129,872,875,520 bytes on Lefty and
129,504,833,536 on Righty. The reproducer supports
`vocab-panel-exl-pipeline-hc-dot4a`. The BF16 draft remains
slightly faster on short code at 17.5996.
[Combined integer-dot serving receipts](benchmarks/2026-12-03-spark-target-layout/vocab-panel-exl-pipeline-hc-dot4a-http/).

The split shared-expert exchange at 7be7f11 matched both
45-layer captures, three retained prefixes and tree commit.
Its four-row fixture ranged from 140.298 to 149.505 ms,
overlapping the matched fused-exchange control. The paired
serving check is queued.

The 44fbd60 hyperconnection candidate shares one denominator
between two coefficient warps in the same CTA and keeps each
dot product’s original FP64 lane and shuffle order. Its host
and device builds passed. The paired numerical gate and
serving check are queued with the original launch as control.

The split exchange at 7be7f11 matched all eight caller
streams and ran at 16.9811 code and 16.3729 math. Its matched
fused-exchange control reached 16.9771 and 16.3080. Keep
the split path opt-in pending a measured reduction in
exposed communication.

The shared-denominator CTA at 44fbd60 matched both 45-layer
captures and the tree and retained-prefix tests. Its four-row
fixture ranged from 142.893 to 145.365 ms. The full caller
run is queued.

Both Sparks report identical checkpoint indices for physical
loading. Expert order makes 6,006 and 5,935 backwards offset
moves for ranks zero and one. Physical order removes them
and changes the grouped read counts from 12,195/12,096 to
11,952/11,927. The optional loader at 9188006 starts DMA from
the same two pinned buffers and keeps the exact expert pointer
table. The paired numeric and load-time comparison is queued.
[Checkpoint range inventory](benchmarks/2026-12-03-spark-target-layout/expert-load-order/).

The shared-denominator warp pair at 44fbd60 maintained all
1,280 caller IDs and yielded 16.9711 code and 16.2951 math
medians. The vector-load control without the shared CTA
normalizer measured 16.9771 and 16.3080. Leave it opt-in.

Both Sparks verified the exact Lablup draft payload after
staging. The initial serving attempt was rejected before
launch because it still used the Inco checksum. The paired
launcher now registers the specific Lablup revision. Retry
source 1a569d837de338694de39f6ca58da2dc9f099b54 changes only that launcher
relative to the validated target and reruns serving with
the already verified target captures.

A fresh 04770d0 worktree reproduced the combined integer-dot
draft. The native medians were 17.5717 code and 17.4736 math,
with 17.7231 and 16.0625 on the longer contexts. Both pinned
45-layer hashes passed and all 1,280 caller IDs matched.
The release verifier exited 2 for the unmet 100 tokens/s gates.
[Independent integer-dot serving receipts](benchmarks/2026-12-03-spark-target-layout/vocab-panel-exl-pipeline-hc-dot4a-repeat-http/).

Physical checkpoint ordering at 9188006 matched both numerical
captures, all retained prefixes and the tree gate. It spent
76.699 and 57.699 seconds loading routed weights on the two
ranks. Recent warm expert-order controls measured 77.119/57.102
and 77.633/56.416 seconds. These runs show similar warm startup
time. The paired serving run is queued.

The same four-row warp target with the Lablup checkpoint
matched all 1,280 native greedy tokens. It measured 15.1165
code and 13.2878 math. Code required 63 verification rounds
compared with Inco’s 54, and math required 72 instead of 57.
The pinned Inco draft remains faster on the frozen suite.
[Agentic comparison](benchmarks/2026-12-03-spark-target-layout/vocab-panel-agentic-w4-http/).

The physical-order loader at 9188006 completed the full
caller suite with exact output. It loaded routed weights in
77.697 and 57.065 seconds and measured 16.7793 code and
16.0249 math. The original expert order remains the default.

The experimental DFly2 branch pins the public Q4_K GGUF at
revision 07c46b4bab7f1f73e71c4dbcbade6e6485707219, with SHA-256
996cd15615e832e1bd2aa647e10c3369851a5b9d45bb6916904d7e8829686673.
The independent manifest comparison matched all 93 tensor
names, dimensions, formats and offsets. The native reader
rejected a truncated header. At fe31ebe, the Vyb upload
path stages each rank’s half of the routed experts and the
remaining packed tensors. The paired upload check is running.
[DFly2 loader branch](https://github.com/rickenator/VybForge/tree/codex/spark-dfly2-loader)

DFly2 loaded all 93 checkpoint tensors into a packed CUDA arena of
3,157,257,472 bytes per rank on Lefty and Righty. The first query
projection replayed on an explicit stream and matched 3,072 scalar
Q4_K reference values per rank. Reproduce with
`VYBFORGE_DFLY2_PROJECT_PROBE=1 bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-dfly2-load.sh TAG`
on the DFly2 branch.
[Raw upload and projection receipts](https://github.com/rickenator/VybForge/tree/4f0338a/doc/benchmarks/2026-12-03-spark-target-layout/dfly2-probes)

The projection fixture exposed a Vyb ownership bug. An owned
temporary created on the right of a short-circuit expression was
released outside its defining block, causing LLVM dominance errors
and an erroneous successful exit. Vyb scopes cleanups to the
evaluated operand and loop condition and now fails the build on
an invalid function. The original reproducer passed both AOT
verification and JIT execution. The Vyb runner passed 75 ownership
tests and 46 basic tests using compiler SHA-256
b84e8eeee0bc774e4e2f3323e55fdbed16e290b4e8ba1f531a373e07110322d5.
[Vyb compiler fix](https://github.com/rickenator/Vyb/commit/87a148e4)

The six-row packed query projection shares each Q4_K decode across
the six activation rows. CUDA-event medians on Lefty and Righty
were 18.45 and 18.45 microseconds, compared with 74.95 and
73.82 microseconds for six single-row graphs. Each rank checked
27,648 values against the scalar reference.
[Projection timings](https://github.com/rickenator/VybForge/tree/7a234eb/doc/benchmarks/2026-12-03-spark-target-layout/dfly2-probes/device-dfly2-batch6-profile-v1)

The target now retains group selections alongside the committed
latents from layers 35, 39 and 43 when DSA donation is enabled.
The paired 45-layer gate checked the selected groups and live latents
at committed position 22 and matched both frozen numerical captures.
Replay with
`bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-dfly2-donation-gate.sh TAG`
on the DFly2 branch.
[Target donation gate](https://github.com/rickenator/VybForge/tree/ab6b7db/doc/benchmarks/2026-12-03-spark-target-layout/dfly2-probes/device-dfly2-donation-gate-v1)

The DFly2 branch captures the complete six-row attention computation,
including Q4_K query, provisional KV and output projections, Q8_0
key absorption and value expansion, and device-resident softmax over
the selected target latents. The first graph used a bidirectional draft
block. The pinned checkpoint's conversion contract specifies a causal
draft block, so aad332b limits each query to its own provisional prefix.
Both Sparks confirmed that changing the final draft row leaves the
first five rows byte-identical. Each rank also matched the scalar
router on 36 expert selections and mixture weights.
[Attention and router receipts](https://github.com/rickenator/VybForge/tree/080298b/doc/benchmarks/2026-12-03-spark-target-layout/dfly2-probes)

The packed expert fixture matched an independent scalar reference
for each rank’s owned routes and for the FP32 NCCL sum. The three
draft layers with hyperconnections then replayed in 12.56 ms with
matching output digests on both Sparks.
[Three-layer replay](https://github.com/rickenator/VybForge/tree/e6212d9/doc/benchmarks/2026-12-03-spark-target-layout/dfly2-probes/device-dfly2-trunk-v1)

With the full 45-layer target and the 3,157,257,472-byte local draft
arena both resident, the body used live DSA selections and latents
at position 24, real token embeddings, and the target’s last hidden
row. It replayed in 14.95 ms and matched across the two Sparks.
Both 138-tensor target captures still matched the frozen reference.
The full correction and shared-head draft chain reproduced the six
IDs 198,220,1509,220,16,13 on both ranks in 52.43 ms. These are an
anchor and five candidate IDs. Serving commit c2d5ef1 passes them
through the native six-row greedy verifier in the frozen caller suite.
[Live paired proposal receipts](https://github.com/rickenator/VybForge/tree/4361a51/doc/benchmarks/2026-12-03-spark-target-layout/dfly2-probes/device-dfly2-live-decode-v1)

The six-row native DFly2 serving run matched all 1,280 frozen greedy
tokens and sustained 10.4522 tokens/s on code and 8.96303 on math.
The four-row variant also matched all 1,280 tokens and increased the
medians to 12.2428 on code and 10.488 on math. The published four-row
DFlash configuration remains ahead at 17.5717 and 17.4736.
[Six-row serving](https://github.com/rickenator/VybForge/tree/4a92006/doc/benchmarks/2026-12-03-spark-target-layout/dfly2-six-http)
[Four-row serving](https://github.com/rickenator/VybForge/tree/10bd167/doc/benchmarks/2026-12-03-spark-target-layout/dfly2-four-http)

With the frozen target gate still byte-exact on both ranks, CUDA events
put the six-row DFly2 body at 14.07 ms, its five correction steps at
6.57–6.66 ms combined, and its five sequential vocabulary projections at
31.16–31.26 ms combined. The independent proposal experiment collapses
those vocabulary scans by projecting the draft body rows together.
Each emitted token still goes through exact EXL3 target verification.
[Paired stage profile](https://github.com/rickenator/VybForge/tree/2b6ffa5cdd27af86a1ad02c421d3ee44427fbe70/doc/benchmarks/2026-12-03-spark-target-layout/dfly2-probes/device-dfly2-profile-six-v1)

The wide verifier experiments reproduced their 45-layer captures on both
Sparks. The 40-token code diagnostics preserved the frozen greedy prefix,
with 24 timed tokens per run. The active expert baseline measured 3.07771
tokens/s, the DSA panel measured 3.56718, the live vocabulary panel
measured 3.80892, and the live FFN panel measured 3.81801. Each completed
diagnostic requested 18 lookup candidates and accepted two across 37
target passes. Full serving still uses the faster four-row baseline.
[Wide comparison and reproduction](benchmarks/2026-12-03-spark-target-layout/wide-active-prefix/)

The body-only DFly2 proposal head passed the full suite with all 1,280 IDs
equal to greedy. Code measured 9.55477 tokens/s and math 9.2054. The
corrected four-row draft kept more accepted candidates. The int4
vocabulary experiment keeps the correction stage and compresses only its
proposal head. The target retains its original BF16 vocabulary shard.
[Parallel proposal head receipts](https://github.com/rickenator/VybForge/tree/fb1522d/doc/benchmarks/2026-12-03-spark-target-layout/dfly2-body-head-http)
[Draft-only cache implementation](https://github.com/rickenator/VybForge/commit/b71b46c)

The draft-only packed vocabulary at b71b46c stores signed int4 codes
with one FP32 scale per 32 weights. The decoder quantizes draft
activations per group and projects with DP4A. This experiment retains
the sequential correction and leaves target weights, routing, and
acceptance unchanged. At four rows, the paired caller suite matched
all 1,280 reference IDs and sustained 13.1916 tokens/s on code and
11.1188 on math. The six short runs each timed 144 of 160 emitted IDs.
The longer prompts reached 12.5359 and 10.8189. Peak sampled device
use was 129,762,516,992 bytes on Lefty and 129,623,355,392 on Righty.
[Packed DFly2 receipts](https://github.com/rickenator/VybForge/tree/ee2e0c7/doc/benchmarks/2026-12-03-spark-target-layout/dfly2-q4-head-http)

The same packed representation is now used by an opt-in three-row
DFlash head at 6d2b1d4. It shares each packed load across the three
proposal logits. The frozen four-row EXL3 target and reference
reproducer remain in the verification path. The native harness is
running the numerical gate and eight paired requests with
`VYBFORGE_BENCH_DFLASH_VOCAB_Q4=1 bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh TAG vocab-panel-exl-pipeline-hc-dot4a`.
[Three-row draft implementation](https://github.com/rickenator/VybForge/commit/6d2b1d4)

Commit 6c5bbb8 verifies live widths 1, 3, 5, 7, 4, and 2 with
the complete 45-layer paired capture and actual partial rollback.
Both rank files matched the frozen reference. Event timing on a
separate teacher-forced window after the same warm prompt measured
195.18 ms at one row, 242.59 ms at four, 317.88 ms at eight, and
436.28 ms at sixteen. At perfect acceptance and zero draft time,
the full-width scheduled pass would yield 36.67 tokens/s. This
measurement applies to this execution path and context.
[Active width measurements](benchmarks/2026-12-03-spark-target-layout/wide-active-prefix/live-fidelity/gate/)

Moving KDA convolution preparation, compact recurrence and gated RMS
to the live prefix at 42daa88 matched both 138-tensor numerical files
and the entire 40-token CLI greedy prefix. The short code diagnostic
reached 4.83578 tokens/s over 24 measured tokens with p50/p95 caller
gaps of 202/223 ms. Relative to the same wide path before the state
change, its earlier rate was 4.08094 with p50/p95 of 243/251 ms.
[Wide KDA state receipts](benchmarks/2026-12-03-spark-target-layout/wide-active-prefix/kda-state/)

Active hyperconnection preparation at 340246a kept both changing-width
captures byte-exact. The paired median one-row pass fell to 189.31 ms,
compared with 195.18 ms in the prior gate. The sixteen-row median was
448.12 ms, compared with 436.28 ms. The separate resident EXL3 worker
trial at d1e74d7 uses a fixed grid over the device-selected prefix of
expert groups and preserves the original reduction inside each tile.
[Hyperconnection receipts](benchmarks/2026-12-03-spark-target-layout/wide-active-prefix/hc-live/gate/)
[EXL3 worker implementation](https://github.com/rickenator/VybForge/commit/d1e74d7)

At 591182e the router projects and selects only real candidates in the
wide verifier. The paired gate matched both numerical references and
all 40 CLI tokens matched greedy. The short code diagnostic measured
5.27357 tokens/s over 24 timed arrivals, with p50/p95 of 186/198 ms.
[Active router receipts](benchmarks/2026-12-03-spark-target-layout/wide-active-prefix/router-live/)

The packed three-row DFlash proposal head at 6d2b1d4 passed the complete
paired numerical and serving suite. Code reached 17.9574 accepted tokens/s
and math 17.5204 over three runs of 144 measured tokens each. Extended
code and math reached 17.7144 and 16.7461, respectively. Every one of the
1,280 emitted tokens matched greedy and both ranks completed all eight
requests. The original target vocabulary remains BF16. The same source
is running through a clean repeat and matched BF16/int4 stage traces.
[First paired packed DFlash suite](https://github.com/rickenator/VybForge/tree/70b63f1ca35afb384e2bce4be2e987835ca3213e/doc/benchmarks/2026-12-03-spark-target-layout/dflash-q4-vocab)

The resident EXL3 schedule at d1e74d7 preserved all 1,280 caller IDs
and both numerical captures. The medians were 17.4144 on code and
17.2249 on math. The target-gate window timings overlapped the
reference. Retain the original tile grid for the current best
four-row configuration.
[Resident expert worker receipts](benchmarks/2026-12-03-spark-target-layout/exl3-workers/)

The opt-in attention relay at 3557bb2 computes the first four ordered
FP32 partials on rank zero. Rank one receives that sum, continues with
its four partials, and sends the final value for both ranks to widen.
Each message carries one FP32 value per output, compared with four in
each direction for the existing all-gather. The paired launcher is
checking both numerical outputs and caller throughput before adopting it.
[Ordered attention exchange implementation](https://github.com/rickenator/VybForge/commit/3557bb2)

The clean packed DFlash repeat at the same 6d2b1d4 source returned
17.8904 code and 17.5055 math tokens/s with exact parity on all eight
requests. Matched traces on its fourth code round put BF16 proposal
vocabulary at 3.11–3.16 ms and the packed scan at 1.09–1.38 ms. The full
draft phase was 11.57–11.58 ms and 11.19–11.21 ms, respectively. The
target remained roughly 137–141 ms. Both profiled rounds emitted
three tokens. The proposal scan accounts for a small share of the
remaining end-to-end latency.
[Independent repeat and matched traces](https://github.com/rickenator/VybForge/tree/9195ceedeaa01824f7b7ee69f5ab67a9f595c2e0/doc/benchmarks/2026-12-03-spark-target-layout/dflash-q4-vocab)

The ordered attention relay at 3557bb2 completed both 45-layer numeric
captures, tree rollback, and all eight paired HTTP requests. All 1,280
caller IDs matched greedy. The four-row medians were 17.7602 code and
17.3494 math. Retain AllGather for the current packed-DFlash baseline.
The paired link fixture independently checks rank-ordered cancellation
and exchange latency at one, four, eight, and sixteen rows.
[Ordered attention serving receipts](benchmarks/2026-12-03-spark-target-layout/ordered-attention-relay/)

The native MTP candidate at 39e751e uses the packed draft-only vocabulary
while the target still uses its frozen EXL3 and BF16 weights. The paired
gate matched both numerical files. All eight requests completed on both
Sparks and matched all 1,280 greedy IDs. Code reached 15.1947 and math
15.6182. The per-prefix diagnostic at c1bbe3f advances the exact target
one token per round and records how many additional tokens each draft
matched at that position. Its activity timestamps are for diagnostic
replay. The comparison uses draft coverage and exact emitted IDs.
[Packed MTP serving receipts](benchmarks/2026-12-03-spark-target-layout/mtp-q4-vocab/)
[Per-prefix diagnostic implementation](https://github.com/rickenator/VybForge/commit/c1bbe3f)

The ordered KDA input-sharing experiment at 713b647 passed both full
captures, tree rollback and all 1,280 greedy token comparisons. Its
medians of 17.7844 code and 17.4039 math fell slightly below the
packed DFlash repeat. Keep the current baseline kernel.
[KDA warp-input receipts](benchmarks/2026-12-03-spark-target-layout/kda-warp-inputs/)

The paired draft probe verified 159 consecutive identical positions
per prompt and 640 exact emitted IDs. Even with hindsight, choosing
between DFlash and native MTP reduces the minimum verifier rounds from
53 to 51 on code and from 57 to 52 on math, before either draft's cost
is counted. The small reduction redirects work to target verification.
[Matched draft coverage](benchmarks/2026-12-03-spark-target-layout/draft-coverage/)

Projection load prefetch at d544f44 produced 18.1109 code and 17.6449
math tokens/s. Its clean repeat reached 18.1223 and 17.6579. Both runs
matched both full paired captures and all 1,280 caller IDs. The fourth
code window spent 9.552–9.558 ms in the new projection versus
11.615–12.976 ms in the packed DFlash control.
[Paired prefetch suites and profile](https://github.com/rickenator/VybForge/tree/945777e/doc/benchmarks/2026-12-03-spark-target-layout/hc-project-prefetch)

Publishing one denominator per hyperconnection row at a9182ee reached
18.1841 code and 17.7668 math on the same suite with both captures
and all caller IDs exact. The independent repeat and same-round trace
have been launched on the pair. The native BF16 K8 comparison at
d0ea3cb packs the exact checkpoint words and retains each ordered
split. PTX contains one aligned vector load for eight weights.
[Paired shared denominator serving receipt](https://github.com/rickenator/VybForge/tree/63281ca/doc/benchmarks/2026-12-03-spark-target-layout/hc-defer-norm)
[BF16 K8 fixture and source](https://github.com/rickenator/VybForge/commit/d0ea3cb)

The shared-denominator repeat at a9182ee reached 18.2440 code and
17.8328 math tokens/s, again with exact captures and 1,280 matching
caller IDs. The BF16 K8 probes passed 131,072 four-row and 524,288
sixteen-row partial comparisons per rank. Four-row K8 took
0.1049–0.1144 ms against 0.1367–0.1425 ms on K4. Sixteen-row K8 took
0.1715–0.1780 ms against 0.1865–0.1985 ms with matching CTA geometry.
The four-row target at a49e7ee passed numerical parity and rollback.
The active wide integration at a2d730a builds and is queued.
[Shared denominator repeat](https://github.com/rickenator/VybForge/tree/279e0b1/doc/benchmarks/2026-12-03-spark-target-layout/hc-defer-norm)
[BF16 partials and timings](benchmarks/2026-12-03-spark-target-layout/bf16-k8/)

Three paired profiles of the fourth code window show 91 collectives.
A rank reached a collective sooner relative to its preceding
collective and spent longer inside NCCL in 83–85 of those calls.
The routed-weight replay matched all 40 token IDs from the captured
run. The Vyb comparison found that higher routed bytes aligned with
longer producer time and shorter time in NCCL in 34 of the 38
unequal-traffic layers, counted separately. This quantifies the
producer imbalance behind much of the observed NCCL time.
[Collective and routed traffic receipts](benchmarks/2026-12-03-spark-target-layout/paired-collective-skew/)

The four-row K8 target at a49e7ee completed the paired release suite.
Code reached 18.4924 accepted tokens/s and math 18.0429.
Long code and math reached 18.2579 and 17.1612. Both target captures
and tree rollback passed. Each of the 1,280 caller tokens matched
native greedy. A repeat from the same source is queued.
[K8 serving evidence](https://github.com/rickenator/VybForge/tree/453c4ef/doc/benchmarks/2026-12-03-spark-target-layout/bf16-k8-target)

Source a2d730a passed both full sixteen-row captures with K8.
The true lookup generation replay and changing-prefix gate at
0ad8fab are queued. The expert relocation probe packs a selected
expert output per row, transports it, restores its original assignment,
and calls the ordinary ordered combine. It will measure exactness and
incremental exchange cost at four and sixteen rows.

The clean repeat at a49e7ee reached 18.5019 code and 18.1223 math
tokens/s, with extended runs at 18.2973 and 17.2146. Each of the
1,280 caller IDs matched and both numerical captures passed.
[Four-row K8 release suites](https://github.com/rickenator/VybForge/tree/efbfcf2/doc/benchmarks/2026-12-03-spark-target-layout/bf16-k8-target)

The wide K8 median over paired full-window gate timings was 448.927 ms,
compared with 457.717 ms on the K4 control. Its true sparse lookup
run matched all 40 greedy IDs and slowed to 4.84164 from 5.27357.
Changing active widths 1, 3, 5, 7, 4 and 2 passed on both ranks.
The adaptive tile at 3ee8810 uses all lanes for narrow prefixes while
writing zero partials for padded rows. Its live gate is running.
[Wide K8 gate and real lookup run](https://github.com/rickenator/VybForge/tree/5d22b29/doc/benchmarks/2026-12-03-spark-target-layout/wide-bf16-k8)

The K8 target trace verifies the same fourth code window in 132.16 ms.
The preceding K4 trace took 140.96 ms. The run emitted the same 40
native caller IDs. The one-row wide K8 window measured 205.508 ms with
the adaptive CTA. Live hyperconnection prefetch reduced it to 196.840
ms, and live DSA BF16 projection independently reduced it to 200.509
ms. Both preserve all captures and changing-prefix rollback. Source
65d48d8 combines their device-side schedules.
[K8 critical path and reproducer](benchmarks/2026-12-03-spark-target-layout/bf16-k8/)

The ordered expert relocation probe matched both original FP64 owner
reductions at four and sixteen rows. Added sampled exchange work was
44.76 and 114.94 microseconds respectively. The probe measures the
pack, collective, restore and original combine on the paired link.
[Exact logical-owner relocation fixture](https://github.com/rickenator/VybForge/tree/69a6d32/doc/benchmarks/2026-12-03-spark-target-layout/expert-relocation)

Modal DFlash2 support at 6e0a982 uses the published six layers and
tap order, causal attention, checkpoint-specific RoPE and the long
shared-memory allocation. Its public draft SHA is verified locally.
Staging and the frozen release comparison are in progress. The
four-row causal proposal graph at b2e321d also builds.
[Pinned draft configuration](https://huggingface.co/modal-labs/GLM-5.3-Flash-DFlash/blob/dae6d319510889a7f1ac5242d5b7fb2d5d95eb05/config.json)

The packed draft query and output projections at 3f9f77d reached
18.8531 accepted tokens/s on code and 18.5639 on math. Both frozen
numerical captures passed and all 1,280 caller IDs matched native
greedy. Code took 55 verification rounds rather than the control's
56. Math took 57 instead of 58. Extended math fell to 16.7481
tokens/s. Repeat the frozen suite from the same source to check
run-to-run variation.
[Paired serving receipts](https://github.com/rickenator/VybForge/tree/codex/spark-dflash-q4-query-output/doc/benchmarks/2026-12-03-spark-target-layout/dflash-q4-query-output)

The combined wide path at 65d48d8 matched both paired 45-layer
captures. At widths 1, 2, 4, 8, 12, and 16, the median paired
GPU times were 189.558, 207.529, 240.432, 328.559, 385.006, and
446.623 ms. These are verifier fixture measurements. The
autoregressive lookup replay is queued.

At d346fac the native packed vocabulary shares each weight load
over seven proposal logits. The wider Modal verification is
queued behind the four-row comparison. AOT and PTX builds
passed. The seven-row kernel assembled with no local spills.
[Seven-proposal implementation](https://github.com/rickenator/VybForge/commit/d346fac)

The sixteen-row active-projection branch finished its true lookup
generation at 5.19143 tokens/s over 24 timed arrivals, with all 40
output IDs exact. Two lookup proposals were accepted in 37 passes.
[Changing-width and autoregressive receipts](https://github.com/rickenator/VybForge/tree/c4a5149/doc/benchmarks/2026-12-03-spark-target-layout/wide-k8-active-projections)

The first Modal target gate matched both rank hashes. Source a03f234
fixes the serving code that assumed exactly five draft layers. Both
proposal replay and context append now process the loaded six-layer
graph. The superseded queued jobs were withdrawn before serving and
the corrected full run was queued.
[Six-layer replay fix](https://github.com/rickenator/VybForge/commit/a03f234)

At cf54aa5, the eight-row K8 target uses two four-row groups per block.
The KDA, DSA, and shared expert paths now cover every projection column
with that grouping, including rank-sharded output and the separate
packed matrices. AOT and PTX compilation passed. The complete paired
45-layer gate and eight-row Modal caller study are queued.
[Eight-row target source](https://github.com/rickenator/VybForge/commit/cf54aa5)

The dual-column hyperconnection candidate at 4022a5d matched both
full captures, rollback, and all 1,280 emitted native greedy IDs.
Its short medians were 17.8417 code and 17.4271 math, below the
single-column deferred denominator control. Keep the existing
single-column projection in the serving baseline.
[Paired hyperconnection experiment](https://github.com/rickenator/VybForge/tree/1f6633f/doc/benchmarks/2026-12-03-spark-target-layout/hc-dual-deferred)

The eight-row K8 target at cf54aa5 matched both 138-tensor numerical
captures and retained-prefix rollback. The six rank window timings
had a median of 199.047 ms. This fixture does not measure proposal
acceptance or caller throughput. The native eight-row serving test
is queued. The mixed four/eight K8 graph option is at ffac04d.

Source a408745 uses the full CUDA block for state-panel decay and
update while retaining the ordered FP64 KDA reductions. GPU and
host compilation passed. The paired numerical comparison is queued.
The sixteen-row EXL3 panel candidate at 7e78d30 uses 10,304 shared
bytes per CTA rather than 34,880. Groups larger than four rows
repeat their tile with the existing ordered reduction. The warp
pipeline entry assembled without local spills in the SM86 build.
Its paired changing-width gate and lookup replay are queued.

NVIDIA's GB10 documentation says device allocations lack the
coherency needed for GPUDirect RDMA. The new Vyb probe at 8e674f1
queries CUDA's GPUDirect and DMA-BUF attributes on both ranks,
compares the default NCCL protocol with LL and Simple, and tests
CUDA-mapped host buffers. It verifies every exchanged word.
[NVIDIA DGX Spark support note](https://nvidia.custhelp.com/app/answers/detail/a_id/5780/)

The independent clean 3f9f77d repeat reached 19.0199 accepted
tokens/s on short code and 18.5519 on short math. Extended code
and math measured 18.4781 and 16.7073. The repeat passed both
45-layer numerical captures and all 1,280 native greedy IDs.
Extended math remained slower than the earlier K8 run.
[Both packed draft projection trials](https://github.com/rickenator/VybForge/tree/4db42e9/doc/benchmarks/2026-12-03-spark-target-layout/dflash-q4-query-output)

At e1bd2bf the native DFlash selector consumes the packed proposal
head's FP32 logits through a stable integer-key shortlist. The
ordering uses token ID for ties and retains the original fallback
for BF16 logits. AOT and PTX compilation passed. The current
Modal comparison will establish which width to test with the
selector enabled.

The corrected six-layer Modal draft at a03f234 completed the frozen
suite. Short medians were 18.0882 code and 17.1103 math. Extended
code and math reached 18.7769 and 16.7053. Both full captures and
all 1,280 caller tokens matched. The short suite still favors the
Inco packed-projection build. The wider Modal run is in progress.
[Modal source, staging, and paired receipts](https://github.com/rickenator/VybForge/tree/e1baffa/doc/benchmarks/2026-12-03-spark-target-layout/modal-dflash)

The phased KDA implementation at a408745 passed both numerical
files, retained-prefix rollback, and the tree gate. Its four-row
fixture median was 129.990 ms versus 131.845 ms on the recent
packed-projection control. The trial ranges overlap. The full
caller suite is queued to check whether the change helps.

Source 57b0a5e reuses the wide rank-local packed vocabulary shard
in the narrow graph, avoiding a second copy and using the same
projection arithmetic across widths. The host build passed. Source
9ea33d8 builds a six-row target with five packed proposal rows.
Its frozen verification run with the learned Inco selector is queued.
The independent packed shortlist test at 93e6c55 checks positive
and negative zero, negative scores, ties, nonfinite values and
the tail tile against the native reference.

Eight-row Modal serving at cf54aa5 completed with both numerical
captures and all 1,280 greedy IDs exact. Its short medians were
15.5794 code and 14.4491 math. Code needed 45 verification passes
instead of 57 in the four-row Modal run. Math needed 47 instead of
60. The lower pass count did not offset the wider target.
[Eight-row caller receipts](https://github.com/rickenator/VybForge/tree/7d2a4ef/doc/benchmarks/2026-12-03-spark-target-layout/eight-k8)

Both Sparks reported zero for the CUDA GPUDirect RDMA and DMA-BUF
attributes. All NCCL probe arms returned the exact payloads.
Mapped host allocation did not consistently beat the two bracketed
device controls. Forcing LL cost a median 216.90 and 820.79 µs at
128 and 512 KiB, compared with 37.22–39.99 and 71.14–107.49 µs for
default protocol selection.
[NCCL measurements and reproduction](https://github.com/rickenator/VybForge/tree/69a315b/doc/benchmarks/2026-12-03-spark-target-layout/nccl-mapped)

The sixteen-row EXL3 smaller-panel gate at 7e78d30 matched both
frozen files and retained-prefix rollback. At active widths 1, 2,
4, 8, 12 and 16 the median paired event timings were 189.815,
196.804, 226.784, 292.164, 352.579 and 406.713 ms. The previous
combined layout took 446.623 ms at sixteen rows. The sparse caller
experiment and a separate prefetch comparison are queued.

The packed shortlist probe at 93e6c55 failed on both ranks. PTX
from the pinned compiler used a signed comparison for two UInt32
score keys. VybForge 53bc3aa widens the keys before comparison and
now emits unsigned PTX comparisons. The source fix in Vyb at
4dc62bcf uses unsigned predicates for ordered comparisons of
unsigned integer operands. The new JIT regression failed on the
old compiler and passed on the fixed one. A clean build passed 18
expression, nine type and 19 kernel tests. Its UInt32 GPU fixture
emits `setp.gt.u32`, where the pinned compiler emits `setp.gt.s32`.
Paired shortlist tests are queued with both fixes independently.
The six-row frozen target gate passed. The superseded selector
serving run was withdrawn while waiting for the pair.
[Vyb compiler source fix](https://github.com/rickenator/Vyb/commit/4dc62bcf)

The phased KDA caller suite at a408745 reached 19.1108 tokens/s
on code and 18.8162 on math. Extended code and math measured
18.6964 and 16.8994. Both captures and all 1,280 emitted IDs
matched. A clean repeat is queued. The ordered parallel route
group candidate e75aefa also builds and is queued.
[Paired KDA serving evidence](https://github.com/rickenator/VybForge/tree/codex/spark-kda-phased/doc/benchmarks/2026-12-03-spark-target-layout/kda-phased)

Both ranks passed the shortlist test in two independent ways. The
VybForge workaround uses the pinned compiler; the fixed Vyb build
used the original kernel. Each checked 64 candidate entries.
The new compiler reproduced all 21 production PTX hashes from
the 3f9f77d repeat. Source 50bf85d starts the corrected six-row
serving comparison.
[Packed shortlist and compiler control receipts](https://github.com/rickenator/VybForge/tree/1665b36/doc/benchmarks/2026-12-03-spark-target-layout/packed-selector-order)

The 7e78d30 expert panels matched all 40 native greedy IDs in the
lookup CLI test, improving the 24-arrival rate to 5.45455 tokens/s.
With pipelined loads at 41f556b, active widths 1, 2, 4, 8, 12 and
16 measured 177.097, 192.398, 212.622, 272.916, 324.122, and
385.088 ms in the paired fixture. Both frozen files and all six
changing widths matched. The pipelined live CLI is queued.
[Wide panel gate and native CLI receipts](https://github.com/rickenator/VybForge/tree/codex/spark-wide-exl3-panel/doc/benchmarks/2026-12-03-spark-target-layout/wide-exl3-panel)

The parallel route group candidate e75aefa matched both complete
captures, retained-prefix rollback and the tree gate. Its full
caller comparison is queued. The 103e2cc wide variant splits expert
groups above four rows into separate dispatch groups while
preserving rank assignment order. Host and PTX builds passed.

The parallel route group run at e75aefa reached 19.2051 tokens/s on
short code and 18.7769 on short math. The extended rates were 18.5950
and 16.9074. Both frozen captures and all 1,280 emitted IDs matched.
The combined phased KDA and route grouping test is queued.
[Paired route grouping receipts](https://github.com/rickenator/VybForge/tree/codex/spark-parallel-route-group/doc/benchmarks/2026-12-03-spark-target-layout/parallel-route-group)

The pipelined smaller-panel lookup run matched all 40 greedy output
IDs and reached 5.61666 tokens/s. The numerical gate recorded
41f556b and the CLI recorded documentation-only 6ed5c3f, with
identical native source and launchers. The updated wide reproducer
uses a detached source checkout for both parts. The independent
expert panel dispatch at 103e2cc also passed both numerical captures
and changing-width rollback. Its fixture timings were slower at
most widths. Keep the sequential panel baseline with pipelined loads.
[Paired pipelined panel receipts](https://github.com/rickenator/VybForge/tree/16513ab/doc/benchmarks/2026-12-03-spark-target-layout/wide-exl3-panel/pipeline)

Source 4e8495b captures the causal KDA preparation for all
verification rows in one head-local block while retaining the
exact per-head computation. Host and PTX builds passed. The paired
gate and caller run are queued, along with the four-row Modal
proposal graph and the adaptive four/eight-row Inco comparison.

The clean phased KDA repeat reached 19.1184 code and 18.7037 math
tokens/s, with extended rates of 18.6215 and 16.9233. Both captures,
rollback and all 1,280 caller IDs matched again. Peak sampled device
use was 129,502,654,464 bytes on Lefty and 129,874,583,552 on Righty.
The exact 40-token live trace put recurrent state at 4.350 and
4.317 ms on the two ranks, with the entire target and verification
window at 131.460 and 131.465 ms.
[Clean repeat and paired trace](https://github.com/rickenator/VybForge/tree/a81f38d/doc/benchmarks/2026-12-03-spark-target-layout/kda-phased)

Independent expert panels at 103e2cc matched all 40 output IDs in
the lookup CLI and reached 5.60224 tokens/s over 24 measured arrivals,
with 2,639 ms first-token time and p50/p95 gaps of 174/191 ms. The
pipelined panel control measured 5.61666. Keep its dispatch.
[Expert panel dispatch receipts](https://github.com/rickenator/VybForge/tree/0ded448/doc/benchmarks/2026-12-03-spark-target-layout/routed-panel-groups)

The register-prefetched four-row K8 kernel at e6f7914 compiled with
40 registers and zero spills on the SM86 PTX validation target.
The paired comparison uses the same packed draft query/output and
phased KDA flags as a408745. The first queued launch omitted the
packed draft query/output flag and was withdrawn before reaching
the pair. The matched run uses artifact tag device-target-k8-prefetch-v2.
[Register prefetch source](https://github.com/rickenator/VybForge/commit/e6f7914)

Mixed two/four-row K8 at 6862187 shares the resident target layout
and one packed draft vocabulary shard. The existing rejection policy
selects a two-row target after first-position rejection. The two-row
kernel compiles with 39 registers and no spills on the PTX validation
target. The mixed exact replay gate and paired caller benchmark
are queued.
[Adaptive target source](https://github.com/rickenator/VybForge/commit/6862187)

Source c797e5a adds per-window routed weight group traces to the
diagnostic CLI and a native Vyb reporter. It checks ordered and
disjoint expert ownership, both ranks counting the same emitted
tokens, and every layer accounting for all routed assignments.
The fixture accepts complete balanced routes and rejects duplicate
ownership. The paired code and math replays will turn the single
sample of per-layer rank skew into a complete workload inventory.
[Route inventory source](https://github.com/rickenator/VybForge/commit/c797e5a)

The corrected six-row Inco shortlist run at 50bf85d matched both
frozen captures and all 1,280 caller token IDs. It used 47 and 49
short code and math rounds, compared with 55 and 57 for the phased
KDA control. The wider windows cost more overall. The medians
were 17.1776 and 16.0285 accepted tokens/s, with extended rates
of 17.0535 and 14.0997. Retain four rows for the current live path.
[Six-row exact gate and caller receipts](https://github.com/rickenator/VybForge/tree/1c2b432/doc/benchmarks/2026-12-03-spark-target-layout/six-k8)

Both frozen rank captures passed for the head-local KDA preparation
at 4e8495b, combined phased KDA and parallel expert route groups at
f56fbaf, and the four-row Modal target at ae0d1e3. Their full caller
runs are queued.

Source b63ee60 lets the row-local draft context projection run beside
the target vocabulary head on an auxiliary CUDA stream. Dependency
events order the tap reads and KV update. The verifier still decides
which rows can write the draft KV cache. Host AOT and launcher checks
passed. The complete paired gate and caller run are queued.
[Draft context overlap source](https://github.com/rickenator/VybForge/commit/b63ee60)

The standalone EXL3 occupancy probe reached Lefty but its launcher
passed a literal plus sign to the remote environment command. The
launcher was corrected at 4e5b0b5 and the probe is queued again.

Head-local KDA preparation at 4e8495b reached 19.2488 code and
18.8014 math tokens/s, with extended rates of 18.6432 and 16.9972.
Both captures and all 1,280 emitted IDs matched. The combined
head-local preparation and parallel route grouping source 6955832
is queued for the same checks. Both the adaptive four/two-row K8
candidate and the fixed four-row register-prefetch candidate matched
the frozen numerical captures. The adaptive gate successfully
replayed both widths and the retained-prefix rollback.
[Head-local preparation results](https://github.com/rickenator/VybForge/tree/4799a2a/doc/benchmarks/2026-12-03-spark-target-layout/kda-prepare-batch)
[Combined candidate source](https://github.com/rickenator/VybForge/commit/6955832)

The short causal Modal graph at ae0d1e3 matched all 1,280 caller
token IDs and reached 18.3043 code and 17.2249 math tokens/s.
Extended code reached 18.8976 and extended math reached 16.8028.
The reduction from eight to four draft projection rows kept the
same verification round counts as the earlier fixed four-row
target with the original Modal proposal graph.
[Short Modal graph and raw receipts](https://github.com/rickenator/VybForge/tree/88fa710/doc/benchmarks/2026-12-03-spark-target-layout/modal-dflash-four)

The route-window code diagnostic at c797e5a matched all 160 greedy
IDs and accounted for 2,310 layer-window pairs over 55 windows.
The sum of per-layer rank maxima was 414,004,371,456 logical expert
bytes. Perfectly equalizing the same expert traversals would reduce
that figure to 367,008,325,632 bytes. At the sampled bandwidth of
226.051 GB/s per Spark, these estimates give 86.82 and 97.93
tokens/s for the routed weights alone. The numbers describe this
route sequence under the measured streaming-bandwidth assumption.
They use group counts and packed bytes per expert. The analogous
full math diagnostic is queued.

The adaptive two/four-row K8 build at 6862187 reached 19.7558 code
and 19.0375 math tokens/s with both full captures and all 1,280
greedy IDs exact. Short code used eight narrow windows and math
used nine. Extended code and math reached 18.4568 and 16.5498.
The matched four/eight-row alternative reached 17.9328 and
18.0678 on the two short workloads. The register-prefetched K8
alternative reached 19.0049 and 18.5854. The phased KDA and route
grouping combination reached 18.9250 and 18.1749. Each candidate
matched its frozen captures and all caller tokens.
[Adaptive two/four-row serving receipts](https://github.com/rickenator/VybForge/tree/40bd363/doc/benchmarks/2026-12-03-spark-target-layout/adaptive-two-k8)

The complete math route replay accounted for 2,394 layer-window
pairs over 57 windows. It matched every caller ID. The original
rank layout represents 419,708,510,208 packed bytes along the
synchronized layer critical path. Perfect balance over the same
measured routes would reduce it to 369,746,817,024 bytes and
estimate 97.21 tokens/s for routed weights alone at the sampled
226.051 GB/s per Spark.
[Code and math route receipts](https://github.com/rickenator/VybForge/tree/054a625/doc/benchmarks/2026-12-03-spark-target-layout/route-windows)

The EXL3 panel occupancy probe reported two blocks per SM for the
large expert panel and three for the small one on both Sparks.
The small pipelined panel used 10,304 shared bytes and 80 registers
per thread. Godzilla ptxas accepted a 64-register ceiling without
reported spill loads or stores. A CUDA driver JIT probe will check
the actual register count and occupancy before a full wide run.
[Measured occupancy receipts](https://github.com/rickenator/VybForge/tree/6f1b15b/doc/benchmarks/2026-12-03-spark-target-layout/wide-exl3-panel/occupancy)

Repeated request logs showed a small upward host RSS slope. A
CPU-only Vyb probe reproduced a 18,992 KiB increase between the
first and fifth samples over 400,000 calls, for both initialized
and overwritten structs holding an owned token vector. The caller
deep-copied the result and abandoned the transferred buffer. Vyb
a93fdc2f gives the destination that ownership directly and copies
borrowed returns before the source can be released. Host AOT,
175 language tests, and all 21 frozen production PTX hashes passed.
The fixed AOT probe sampled 260 KiB and 248 KiB growth over that
interval for declaration and overwrite respectively. The adaptive
VybForge server at 674f7e8 also reads the checked token IDs
directly from its pinned verifier report. Its paired benchmark
is queued.
[Vyb ownership fix](https://github.com/rickenator/Vyb/commit/a93fdc2f)
[Native pinned-verdict source](https://github.com/rickenator/VybForge/commit/674f7e8)

The allocation-free adaptive verdict at 674f7e8 matched both
45-layer numerical captures, mixed rollback, and all 1,280
caller IDs. Short medians were 19.7585 and 19.0149. Process
RSS between the first and eighth completed requests rose
68 KiB on Lefty and 96 KiB on Righty. The report still shows
a small host RSS trend despite removing the verdict vector.

The separate draft context overlap candidate at b63ee60 reached
19.2952 code and 18.9150 math tokens/s with exact parity.
The adaptive version runs the same overlap during four-row
windows and retains serial projection during two-row windows.
Its mixed gate passed both captures and its caller suite is queued.
[Fixed four-row context overlap receipts](https://github.com/rickenator/VybForge/tree/6cd67a2/doc/benchmarks/2026-12-03-spark-target-layout/draft-context-overlap)

Vyb ee508469 removes a 65,536-slot scan from retired buffer release
and uses one lock across the pool and string registry. The CPU
verdict probe took 32.38 seconds with the original quarantine and
0.19 seconds with the indexed version. The eight-thread, 1.2 million
buffer stress passed both directly and with AddressSanitizer.
168 language tests passed. The full native executable linked on
Godzilla after ad381b81 exported the same positioned-read helper
available to the JIT. VybForge 5fdce26 stages the compiler and
runtime by digest for the paired AOT benchmark.
[Quarantine and native-link source](https://github.com/rickenator/Vyb/commit/ad381b81)
[Paired AOT source](https://github.com/rickenator/VybForge/commit/5fdce26)

### DSpine2 draft and paired acceptance

Adaptive source 7bf6d87 reached 19.9584 accepted tokens/s on code and
19.3081 on math, with extended-context rates of 18.7451 and 16.7734.
It passed both 138-tensor, 45-layer captures, mixed-width rollback,
and every one of the 1,280 greedy output IDs. Peak sampled use was
128,911,294,464 bytes on Lefty and 129,894,019,072 on Righty.
[Paired adaptive serving receipts](https://github.com/rickenator/VybForge/tree/fbd7923/doc/benchmarks/2026-12-03-spark-target-layout/adaptive-fast)

The experimental DSpine2 forward pass at bf0194b uses the native Vyb
draft with adjacent feature injection. Its draft revision is
2c0a63b99802d00a2f2786adb809b5e5abb47567, with SHA-256
2987dd110a43d09dd0caf71f308e3b586bd10504eb13b553091cbfe131edc55e.
Four-row verification matched both numerical captures and all 1,280
greedy caller IDs. Medians were 16.7578 on code and 16.4177 on math,
with 15.9947 and 14.8133 at extended context. Code accepted 104
draft tokens in 55 rounds, and math accepted 102 in 57. This uses a
sixteen-row draft, with three candidates consumed per target round.
The wide forward-only and separate device-side discrete refinement
runs are in progress. The four-row refinement scores up to 16
candidates per rank, then chooses each next proposal on the GPU.
[DSpine2 four-row paired receipts](https://github.com/rickenator/VybForge/tree/3b03280922f870c6ef84629a7804d341bef460c3/doc/benchmarks/2026-12-03-spark-target-layout/dspine2)
[Discrete refinement source](https://github.com/rickenator/VybForge/commit/6ca83c3)

To reproduce the four-row result from a clean checkout of bf0194b,
stage the pinned draft with stage-dspine2.sh, then run
reproduce-verified.sh RUN_TAG dspine-two-rank from the same benchmark
directory. Set VYBFORGE_BENCH_DSPINE_ROWS to 16 for the revised wide
source or VYBFORGE_BENCH_DSPINE_REFINE to 1 on the refinement branch.

The first paired AOT serving attempt linked cleanly on both ranks
and passed the separate JIT numerical gate. Its rank zero executable
returned 1 before the first model-load memory record. A lightweight
probe on Lefty matched JIT and AOT environment values, fixed code
prompt length and integer parsing. Source b2a3e13 adds explicit
input and CUDA failure diagnostics for the next AOT run.

The isolated 64-register EXL3 panel variant matched both 45-layer
captures and all 40 lookup diagnostic IDs. Rank zero median time
for a filled 16-row verification was 396.955 ms against 385.088 ms
with the existing register budget. Its caller diagnostic measured
5.42005 tokens/s. Keep the existing register budget.

The sixteen-row DSpine2 control at 6eebacc matched both complete
45-layer captures and all 1,280 output IDs. It reached 8.16743 tokens/s
on code and 8.25215 on math. The code request used 45 rounds and 114
accepted draft tokens, compared with 55 rounds and 104 accepted at
four rows. Math used 44 rounds and 115 accepted, compared with 57 and
102. Median positive code gaps were 448–451 ms with the wide target
and 165–167 ms with four rows.
[Sixteen-row receipts](https://github.com/rickenator/VybForge/tree/747faea/doc/benchmarks/2026-12-03-spark-target-layout/dspine2/http-wide)

The discrete predecessor refinement at 6ca83c3 matched both complete
captures and all 1,280 output IDs with the four-row target. Code
reached 16.0018 tokens/s and used 57 rounds. Math reached 17.3745
and used 54 rounds. With the same draft, keep both refinement settings
available until the wide and adaptive controls finish.
[Four-row refinement receipts](https://github.com/rickenator/VybForge/tree/79984e0/doc/benchmarks/2026-12-03-spark-target-layout/dspine2-refine/http-four)

Adaptive source 3c1eac1 chooses 2, 4, 8 or 16 active target rows
from the last accepted prefix using resident graphs. The paired gate
and caller suite are running. Its child candidate 2f6f50d also skips
the unused rows in the draft vocabulary projection
and limits discrete refinement to the requested proposals.
Both compile to native Vyb and the new device code passes ptxas.
[Adaptive target source](https://github.com/rickenator/VybForge/commit/3c1eac1)
[Draft prefix source](https://github.com/rickenator/VybForge/commit/2f6f50d)

A diagnostic at 484ba77 drives the actual sixteen-row GPU verifier
with perfect proposals from a frozen trace. It checks each emitted
ID and labels its timing as oracle diagnostic. The Vyb verifier
rejects oracle logs as evidence for the serving benchmark. Use this
test to isolate the target cost before investment in longer drafts.
[Verifier oracle source](https://github.com/rickenator/VybForge/commit/484ba77)

A standalone AOT executable on Lefty initialized CUDA with return code
zero. A separate build using the server entry guards also accepted
the intended mode and 60-token prompt. The complete instrumented AOT
benchmark at d0ea34c is queued on both ranks.

### Perfect-proposal verifier and routed traffic

The uninstrumented target-only diagnostic at 484ba77 verified ten
windows on each frozen workload, with all 149 supplied proposals
accepted and all 160 emitted IDs exact. It measured 38.2572 tokens/s
on code and 38.5027 on math over 144 CLI arrivals. Median positive
gaps were 417 and 413 ms. This is a timing of the current target
with supplied proposals and zero draft-model execution.
[Code and math target timing](https://github.com/rickenator/VybForge/tree/c5b3c19/doc/benchmarks/2026-12-03-spark-target-layout/verifier-oracle)

The separate code inventory at 3ece633 recorded 197,953,806,336
logical routed weight bytes along the larger rank at each layer,
or 183,466,303,488 with perfect placement. The prior narrow
DFlash code inventory recorded 414,004,371,456 bytes for the same
emitted sequence. At 226.051 GB/s, the wide layout estimates
181.57 tokens/s for routed weights alone. The estimate leaves
dense weights, state, activations and all other operations outside
its scope. CUDA DRAM profiling remains restricted on these hosts.
[Routed weight inventory](https://github.com/rickenator/VybForge/tree/fdadf9d/doc/benchmarks/2026-12-03-spark-target-layout/verifier-oracle-traffic)

Adaptive active-width DSpine at 3c1eac1 matched both full captures
and all 1,280 output IDs at 10.669 code and 10.8328 math tokens/s.
The measured fast two- and four-row target combined with the
DSpine2 draft at be7be73 matched both captures, mixed rollback and
all 1,280 IDs at 18.0496 code and 17.5889 math. No DSpine variant
has crossed the current 19.9584 and 19.3081 native serving result.
[Adaptive DSpine receipts](https://github.com/rickenator/VybForge/tree/69b2750/doc/benchmarks/2026-12-03-spark-target-layout/dspine2-active)
[Fast short-graph DSpine receipts](https://github.com/rickenator/VybForge/tree/0effb560300b3cf51dab7a9ba0cd18ea4dbd765a/doc/benchmarks/2026-12-03-spark-target-layout/dspine2-fast-target)

The EXL3 shared-bank layout at a65a738 and four-warp kernel at
e0aa4e6 both pass the full sixteen-row numerical and changing-prefix
rollback gate. The SM121 assembler reports 62 registers and zero
spill loads or stores for the new four-warp kernel. Their fixed-code
verifier comparisons are queued. Source 92dc19b also parallelizes
the compact KDA state updates without reassociating the dot products.

The Vyb router candidate at fa1a82c computes conservative score
intervals, then recomputes the original ordered FP64 dot for every
expert that can reach the eighth-largest lower bound. If more than
32 experts qualify, the graph evaluates all 288 exact scores.
The frozen numerical and verifier comparison is queued.
[Router intervals and reproduction](https://github.com/rickenator/VybForge/blob/fa1a82c/doc/benchmarks/2026-12-03-spark-target-layout/router-interval.md)

The instrumented paired AOT run at d0ea34c fails in rank zero
cuDevicePrimaryCtxRetain. A standalone CUDA-only AOT build
previously returned zero. The CUDA initializer disassembly is the
same in both executables apart from addresses. A driver result
probe and a paired CUDA/NCCL linkage control are queued under the
same hardware lock.

### AOT driver fix and wide verifier comparisons

The full AOT process returned CUDA driver error 999 from
`cuDevicePrimaryCtxRetain` on Lefty. The same initializer succeeded
in a minimal CUDA/NCCL process. The full ELF exported Vyb's
`open`, `close` and `isdigit`, allowing them to interpose on
libc calls inside the driver. Relinking with a private symbol map
restored a zero return on both Sparks. The upstream Vyb fix at
1b9ae2ad hides program symbols in executable builds and preserves
the exports of standalone compile objects. A small C shared library
reproduces the issue with the original compiler and passes with the fix.
[Vyb compiler regression](https://github.com/rickenator/Vyb/commit/1b9ae2ad)

The clean paired AOT run at b32333a passed the exact full-stack
gate, mixed rollback and all 1,280 output ID comparisons. Its single
stream reached 19.7965 code and 19.0830 math tokens/s. Extended code
and math reached 18.5495 and 16.6128. Peak sampled device bytes
were 129,445,707,776 on Lefty and 129,859,244,032 on Righty.
The JIT serving best remains 19.9584 code and 19.3081 math.
[AOT raw receipts](https://github.com/rickenator/VybForge/tree/d799a2c/doc/benchmarks/2026-12-03-spark-target-layout/adaptive-aot)

For the fixed code diagnostic with supplied proposals, EXL3 panel
padding measured 37.7062 tokens/s. The 128-thread panel measured
38.94, and compact KDA phasing measured 37.3735. The original
verifier measured 38.2572. These are single diagnostic runs with
exact target IDs, without a live draft model.
[128-thread EXL3 receipts](https://github.com/rickenator/VybForge/tree/1776c03/doc/benchmarks/2026-12-03-spark-target-layout/exl3-panel-128)

The router interval gate crashed after checkpoint vocabulary
resolution on both ranks. The corrected standalone fixture ran but
returned status 3 before score comparison. Instrument the fixture
launch and synchronization statuses before retrying a full load.

At 1b30bf1 both wide-head PTX modules assembled and the serving
host compiled. The paired gate reached the ordinary reference
timing but returned status 7 when entering the active-prefix head.
540f3c1 adds initialization status and starts a clean rerun.
[Wide vocabulary source](https://github.com/rickenator/VybForge/commit/540f3c1)

### Interval fault fixes, composition and wider traffic

CUDA status 716 in both new screens came from FP32 shared accesses.
Vyb's FP32 shared intrinsics expect byte offsets, while the FP64
intrinsics take element indexes. The emitted PTX exposed unaligned
FP32 addresses. Commits bd1dec6 and 595433b restore four-byte
alignment in the router and vocabulary reductions.

Both corrected variants matched the 45-layer captures, rollback and
all 160 frozen fixed-code IDs. They accepted all 149 supplied
proposals in ten verification windows. The router measured 38.4205
tokens/s and the vocabulary screen measured 39.1198. The router
fixture also matched all 32 route pairs per Spark including exact
ties and overflow fallback.
[Router fixture](https://github.com/rickenator/VybForge/commit/107b785)
[Router timing](https://github.com/rickenator/VybForge/tree/84cef75/doc/benchmarks/2026-12-03-spark-target-layout/router-interval-code)
[Vocabulary timing](https://github.com/rickenator/VybForge/tree/47514a2/doc/benchmarks/2026-12-03-spark-target-layout/head-interval-code)

The vocabulary candidate compaction at 21960f8 uses a four-warp
ballot per 128-token tile, a shared prefix over the four warp counts,
and exact half-warp rescoring of survivors. It reduces exact CTAs
from 77,440 to 9,680 across sixteen rows. It passed both numerical
captures and all 160 code IDs at 39.2264 supplied-proposal tokens/s.
The eight-row dense weight reuse option at 7299692 also passed both
captures and ID comparison, but reached only 37.0656. The phased KDA
experiment recorded 37.3735. Neither dense alternative is promoted.
[Compact vocabulary receipts](https://github.com/rickenator/VybForge/tree/454193f/doc/benchmarks/2026-12-03-spark-target-layout/head-candidate-tiles)
[Dense K8 receipts](https://github.com/rickenator/VybForge/tree/590e571/doc/benchmarks/2026-12-03-spark-target-layout/k8-reuse-diagnostic)
[Compact KDA receipts](https://github.com/rickenator/VybForge/tree/78292d7/doc/benchmarks/2026-12-03-spark-target-layout/kda-phases-diagnostic)

The first combined gate stopped with CUDA status 700 at the first
MoE layer, layer 3. Its EXL3 artifact hash differed from the passing
standalone panel. The combined build had kept the 10,304-byte
scratch limit after importing the kernel that needs 10,560 bytes.
5cceaa1 restores the tested size and reproduces the standalone
panel PTX hash 4e8bc446de7de011136970b1147d0bd6377f12ad67c0bbcc5cef3fa1c86eeebd.
The new gate runner also terminates the paired benchmark peer once
a failed rank exits without a capture marker. Simulated success and
failure on either side passed. Its cleanup targets the recorded
timeout process in the per-run staging directory.
[EXL3 scratch fix](https://github.com/rickenator/VybForge/commit/5cceaa1)
[Paired gate cleanup](https://github.com/rickenator/VybForge/commit/d264110)

The Vyb traffic replay at 7f7e947 unions the archived exact expert
IDs in adjacent windows. A 32-row grouping reduces logical routed
bytes from 197.95 to 148.90 GB on code and 187.21 to 138.19 GB on
math, down 24.78% and 26.19%. Those values price only the observed
routed-weight footprint and use the measured streaming rate.
They do not measure wider CUDA graph execution or draft acceptance.
[Native traffic measurement](https://github.com/rickenator/VybForge/blob/7f7e947/doc/benchmarks/2026-12-03-spark-target-layout/verifier-oracle-traffic/wider-windows.md)

The paired combined code and math diagnostics on 5cceaa1 are
running. The real serving comparison at 1029b1a ports the exact
router to the 7bf6d87 adaptive graph with parallel route grouping.
The best verified serving result remains 19.9584 code and 19.3081
math tokens/s until that comparison finishes.

### Combined target and live serving results

At 5cceaa1 the pair passed both 138-tensor captures and the
changing-prefix rollback tests. The uninstrumented supplied-proposal
runs verified ten windows and reproduced 160 output IDs on each
workload. Code measured 40.2459 tokens/s and math 40.2797 over 144
timed output tokens. Final acceptance includes drafting and caller
latency, which these diagnostic rates exclude.

The separate code Nsight window took 407.006 ms on each rank.
Uncovered intervals totalled 3.458 and 2.975 ms. Routed EXL3
matvecs took 132.829 and 123.719 ms exclusively. Lefty also spent
36.311 ms exclusively in lossless packed BF16 projections and
22.854 ms in K8 BF16 projections. See the profile for overlap,
collectives and the exact scopes of these intervals.
[Combined verifier receipts and profile](https://github.com/rickenator/VybForge/tree/bc75c15/doc/benchmarks/2026-12-03-spark-target-layout/combined-wide-verifier)

The router screen on the two/four-row native serving graph at
1029b1a passed both numerical captures, mixed rollback and all
1,280 caller-visible output IDs. Fixed workload medians were
19.5785 code and 18.7891 math. Extended code and math reached
18.3136 and 16.3897. Peak sampled device bytes were
128,668,409,856 on Lefty and 129,896,292,352 on Righty. The existing
19.9584 code and 19.3081 math baseline remains faster.
[Exact native serving comparison](https://github.com/rickenator/VybForge/tree/4638437/doc/benchmarks/2026-12-03-spark-target-layout/serving-router-screen)

At 32 planned rows in the archived route replay, four-row EXL3 panels
imply 173.787 GB of uncached logical traversals for code and 169.055 GB
for math. Eight-row panels lower those counts to 154.403 and
146.326 GB. These are calculated traversals before hardware caching.
Kernel fe0f692 keeps the 128-thread geometry and the original FP32
addition order, reusing shared memory after each split phase to hold
eight output rows in 6,720 shared bytes. The SM86 assembler reports
52 registers in the entry, no spills, and the expected shared size.
The paired fidelity and verifier comparison is the next gate.
[EXL3 traversal receipts](https://github.com/rickenator/VybForge/blob/32d4a71/doc/benchmarks/2026-12-03-spark-target-layout/verifier-oracle-traffic/wider-windows.md)

The eight-row EXL3 test at fe0f692 passed both exact 45-layer

captures, changing-prefix rollback and all 160 code IDs. It accepted

all 149 supplied proposals and measured 40.5177 target tokens/s

against 40.2459 with four-row panels in the combined build.

This is one uninstrumented diagnostic per build. Wider target

graphs and live draft acceptance still determine the path to 100.

[Eight-row EXL3 receipts](https://github.com/rickenator/VybForge/tree/codex/spark-exl3-eight-row-phases/doc/benchmarks/2026-12-03-spark-target-layout/exl3-eight-row-phases)
