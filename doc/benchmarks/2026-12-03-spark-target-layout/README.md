# Paired target layout and weight traffic

The four-row EXL3 pipeline with warp hyperconnections and integer-dot
drafting has the strongest paired code and math result on one
configuration. These are single-stream native GLM-5.3 Flash results in
accepted caller tokens per second on Lefty and Righty.

| Build | Code median | Math median | Longer code | Longer math |
|---|---:|---:|---:|---:|
| [EXL3 pipeline with integer-dot drafting](vocab-panel-exl-pipeline-hc-dot4a-http/) at `04770d0` | 17.5417 | **17.4250** | **17.7362** | **16.0321** |
| [EXL3 pipeline with warp hyperconnections](vocab-panel-exl-pipeline-hc-warp-http/) at `04770d0` | **17.5996** | 16.8520 | 16.7930 | 15.4905 |
| [Evict-first EXL3 pipeline](vocab-panel-exl-stream-http/) at `32f1751` | 17.5695 | 16.7910 | 16.7073 | 15.4308 |
| [Routed EXL3 pipeline](vocab-panel-exl-pipeline-http/) at `04770d0` | 17.3473 | 16.6186 | 16.5157 | 15.2964 |
| [Integer-dot draft](vocab-panel-hc-dot4a-http/) at `5a9295f` | 17.0900 | 16.9992 | 17.2848 | 15.6284 |
| [Warp hyperconnections](vocab-panel-hc-warp-http/) at `aa89add` | 16.9912 | 16.2914 | 16.1308 | 14.9782 |

Each short median uses three runs. Each request emitted 160 tokens with
144 timed after warmup. Each build matched both 45-layer numerical
captures and all 1,280 caller token IDs against native greedy. The
completion threshold is 100 accepted tokens/s on each short workload.

Run on Godzilla with fresh tags.

```bash
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
    repeat-pipeline-warp vocab-panel-exl-pipeline-hc-warp
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh \
    repeat-pipeline-integer-dot vocab-panel-exl-pipeline-hc-dot4a
```

The reproduction script checks the pinned compiler and numerical captures
before serving. The receipts contain the source commit, each run,
first-token time, decode percentiles, and peak memory per rank.

The DSA panels and vocabulary path at `ac42593` reached 16.8697 code
and 16.1489 math with the original hyperconnection kernel. The matching
Q4 configuration reached 16.5746 code and 16.4797 math.
[BF16 draft receipts](vocab-panel-http/) and [Q4 draft receipts](vocab-panel-q4-http/).

## Earlier measurements

The DSA panel projection at `a043f09` reached 16.4590 code and 15.8224
math. The separate precast vocabulary head at `291a2c7` measured
16.5708 code and 15.8416 math. Both passed all fidelity checks.
[DSA panel receipts](dsa-panel-http/) and [vocabulary receipts](vocab-precast-http/).


The original batched DSA projections at `1bb1b80` reached 16.0018 code
and 15.3289 math accepted tokens/s with the same numerical and token gate.
Run the same verifier with the `dsa-batch` variant to reproduce it.
[Batched DSA receipts](dsa-batch-http/)


The formatted launcher reproduced the draft block controls on both Sparks.
Rotating KDA recomputation matched the 45-layer branch and rollback fixture
byte-for-byte. Its DFlash2 HTTP run reached 13.8782 accepted tokens/s on
coding and 13.1844 on math. It matched all 1,280 greedy token IDs.

The four-weight layout preserved all 131,072 split partials per rank.
The 256-thread projection took 0.107–0.115 ms on Lefty and 0.113–0.120 ms
on Righty. The corresponding controls took 0.157–0.162 and
0.165–0.169 ms. The full FFN layout matched both 138-tensor tree captures
and all eight greedy streams. It reached 14.1121 code and 13.337 math.
Extending the layout to KDA and DSA matched both tree captures, including
the next-token comparisons after branch commit. Its DFlash2 caller suite
at bccea22 matched all 1,280 greedy tokens and finished eight requests on
both ranks. The short medians were 14.5587 code and 13.8209 math. The
185-token coding and 202-token math contexts reached 13.3482 and 12.3256.
Every request generated 160 caller tokens, including 144 timed tokens.

The optional suffix-copy drafter matched the same sequences at short
medians of 13.9117 and 13.3001, below its matched FFN-layout control.
The six-row target also matched all 138 tensors on each rank. Its three
checkpoint fixture times were 197.93, 207.32 and 200.58 ms per window.
The six-row caller benchmark matched all 1,280 token IDs and measured
13.0719 code and 11.3547 math. The code workload went from 54 rounds
to 47, but the cost of each six-row verification round more than offset
the higher acceptance. The native DFlash tree and adaptive-width trials
use the same frozen target checkpoint and greedy fixture.

## Weight traffic in one warmed four-row verification round

The measured routed descriptor inventory was 487 unique groups on Lefty
and 484 on Righty. The count includes the packed trellis and scale words.
The remaining rows below derive from the loaded checkpoint shapes and the
actual rank split. This is an inventory of weight bytes visited by the
projections and routed path. GPU DRAM counters were unavailable to the
benchmark account, so the inventory does not measure physical reads.

| Weight group | Lefty bytes | Righty bytes |
|---|---:|---:|
| Routed experts and scales | 6,145,830,912 | 6,107,971,584 |
| Packed KDA QKV | 2,643,729,728 | 2,642,420,608 |
| Other KDA dense projections | 1,283,457,024 | 1,283,457,024 |
| DSA projections | 1,548,484,608 | 1,548,484,608 |
| Dense and rank-local shared FFN | 1,962,934,272 | 1,962,934,272 |
| Rank-local vocabulary head | 634,388,480 | 634,388,480 |
| Subtotal | 14,218,825,024 | 14,179,656,576 |

The KDA subtotal counts 34 output projections of 4,096 × 4,096
and 34 sets of four 4,096 × 128 or 128 × 4,096 matrices. The DSA
subtotal counts 11 projection groups with the actual half-width
query, output and latent-value shards. The FFN subtotal counts three
replicated 12,288-wide layers and 42 rank-local 1,024-wide shared
experts. The inventory excludes router and hyperconnection weights,
draft weights, activation reads, recurrence state and NCCL.

At the previously measured 226.051 GB/s streaming rate, one read of
these weights per window would take 62.90 ms on Lefty. A four-row
window would then top out at about 63.6 accepted tokens/s even when
all four rows succeeded and all other work was free. This conditional
roofline applies to the measured weight set and access strategy.
Cache reuse, different route overlap, and a verification strategy that
amortizes the bytes across more outputs can change it.

Run on Godzilla using fresh artifact tags. The main work log records the
hardware probe and frozen toolchain.

```bash
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-bf16-probe.sh 93ba211
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-recurrence.sh b45b0fa
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-ffn.sh ad37b17
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-target.sh bccea22
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-copy.sh 0af7307
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-six.sh 23fffa1
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-branch.sh 3213669
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-route-profile.sh bccea22
```

The four-row proposal tree at 3213669 matched all 138 captured tensors
per rank and all 1,280 caller token IDs. Its short workload medians were
14.503 code and 14.0173 math. Longer context throughput was 13.8129 code
and 13.2122 math. Math required 56 rounds instead of 57 in short runs
and 56 instead of 60 in the longer run. Coding still required 54 rounds
in all three short runs.

The Vyb rank verifier also reports summarized sampled device usage and
process RSS high water from the raw logs. The bccea22 serving suite had
58 device samples per rank and finished eight requests per rank. Sampled
device use peaked at 129,533,018,112 bytes on Lefty and 129,778,855,936 on
Righty. Peak process RSS was 2,292,152 and 2,294,412 KiB respectively.
Device usage includes the unified-memory system's other allocations.


The cached checkpoint revision is `078455ffe6472f9a52fbc1139f58b9db2881b25c` on both Sparks.
Both cached manifest files had SHA-256 `fc7f605275c0a798f78ede4ab8ef6bd06ab6518c6dd54a4e2f07c6dace95e85c`.
The manifest supplies the expected [SHA-256 of each EXL3 shard](checkpoint-exl3.sha256).
All 83 mounted files on each rank matched the expected sizes. The
mounted shard payloads were kept out of the timing window. To verify
their bytes independently, run `sha256sum -c` from the checkpoint directory
with `checkpoint-exl3.sha256` before starting the timed serving run.

The dense split and direct EXL3 warp-load build at 2818bd4 measured
14.8837 accepted tokens/s on coding and 14.1607 on math. Both ranks
completed all eight requests. Its full numerical and rollback gates
passed and all 1,280 caller IDs matched. The same run recorded 13.6558
coding and 12.5863 math at the longer prompt lengths. The proposal tree
retains the higher measured throughput on those two fixtures.

The saved TensorFold v0.6.0 diagnostic container used
`TF_GLM_DENSE=fp8` on both Sparks. That environment setting requests
conversion of the original dense BF16 checkpoint weights. The older
48.33 code and 42.98 math figures use that container's own decode
timing and one request per workload. The Vyb dense layout changes
preserve the BF16 checkpoint bits and original reduction order.
[TensorFold recipe's dense precision options](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold#what-the-patches-change).

## Reproduce the 15.25 code and 14.47 math benchmark

Run this on Godzilla from a checkout of the feature branch. It pins the
tested source and compiler, builds a detached worktree, and checks the
numerical captures against the archived hashes. It then compares all
eight caller traces with the checked-in greedy tokens and reports time
to first token, p50 and p95 arrival gaps, throughput and rank memory.
The exit status reflects the 100 tokens/s release gate.

```bash
bash doc/benchmarks/2026-12-03-spark-target-layout/reproduce-verified.sh paired-recheck-01
```

The launcher uses the established Godzilla build toolchain. Its optional
`VYBFORGE_BENCH_BUILD_VYB`, `VYBFORGE_BENCH_BUILD_STDLIB`, and
`VYBFORGE_BENCH_DRAFT_PATH` settings locate that same compiler, its
stdlib, and the pinned draft file on both Sparks. `VYBFORGE_BENCH_ARTIFACT_ROOT`
selects the output directory. It uses the archived greedy traces and
numerical hashes directly from Git.
