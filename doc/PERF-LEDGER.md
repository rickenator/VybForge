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
